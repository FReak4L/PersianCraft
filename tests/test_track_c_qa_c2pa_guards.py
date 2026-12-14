"""TDD acceptance tests for Track C2: Gate 4 Media QA, runner shared seam, C2PA 2.1+,
fail-closed matting/TASL, billing-safe parallel TTS cancellation, and PR #27/#29/#35 closures.
"""

from __future__ import annotations

import asyncio
import binascii
import json
import os
import shutil
import subprocess
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from persiancraft.compositor.linter import ProjectLinter
from persiancraft.compositor.scene_content import missing_scene_content, normalize_scene_props
from persiancraft.core.container import build_container
from persiancraft.core.db import Database
from persiancraft.core.domain import (
    AudioBlockSpec,
    AudioConfigSpec,
    BeatSpec,
    DisclosureProfile,
    JobStage,
    PluginKind,
    ProjectMeta,
    ProjectSpecV1,
    SfxCue,
    VoiceProvenance,
    WordTimelineV1,
    WordTiming,
)
from persiancraft.core.security import hash_password
from persiancraft.core.settings import Settings
from persiancraft.pipeline import media_qa
from persiancraft.pipeline.media_qa import (
    RECEIPT_SCHEMA,
    MediaExpectations,
    _canonical_sha256,
    run_media_qa,
    verify_receipt,
    write_receipt,
)
from persiancraft.pipeline.preview_queue import plan_contact_sheet_timestamps
from persiancraft.pipeline.runner import (
    ModularPipelineRunner,
    PipelineExecutionError,
    PipelineRunOptions,
)
from persiancraft.providers.export.adapters import MultiPlatformExportProvider
from persiancraft.providers.media.matting import CommercialMattingProvider

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
requires_ffmpeg = pytest.mark.skipif(
    FFMPEG is None or FFPROBE is None, reason="ffmpeg/ffprobe not available"
)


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


def _make_broadcast_video(
    path: Path,
    *,
    seconds: float = 2.0,
    size: str = "320x568",
    bt709: bool = True,
    pix_fmt: str = "yuv420p",
    audio_expr: str | None = "sine=frequency=440:sample_rate=48000",
    audio_seconds: float | None = None,
    audio_filter: str = "volume=-12dB",
    channels: int = 2,
    sample_rate: int = 48000,
) -> Path:
    assert FFMPEG is not None
    a_dur = seconds if audio_seconds is None else audio_seconds
    cmd = [
        FFMPEG,
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=s={size}:r=30:d={seconds}",
    ]
    if audio_expr is not None:
        cmd += ["-f", "lavfi", "-i", f"{audio_expr}:d={a_dur}"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", pix_fmt]
    if bt709:
        cmd += [
            "-vf",
            f"scale=out_color_matrix=bt709:out_range=tv,format={pix_fmt},"
            "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-color_range", "tv",
        ]
    if audio_expr is not None:
        cmd += [
            "-af",
            audio_filter,
            "-c:a",
            "aac",
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            "-b:a",
            "96k",
        ]
    cmd.append(str(path))
    subprocess.run(cmd, check=True, timeout=60)  # noqa: S603
    return path


def _seed_project(container: Any, spec: ProjectSpecV1) -> None:
    container.db.upsert_project(
        project_id=spec.project_meta.id,
        title=spec.project_meta.title,
        status=spec.project_meta.status.value,
        spec_json=spec.model_dump_json(),
    )


def _dummy_synth(block: AudioBlockSpec) -> dict[str, Any]:
    return {
        "audio_bytes": b"fLaC\x00\x00\x00\x22" + f"blk-{block.block_index}".encode(),
        "alignment": {
            "characters": list("تست"),
            "character_start_times_seconds": [0.0, 0.1, 0.2],
            "character_end_times_seconds": [0.1, 0.2, 0.3],
        },
        "ext": "flac",
    }


# ---------------------------------------------------------------------------
# 1. Complete Gate 4 Media QA (media_qa.py)
# ---------------------------------------------------------------------------


@requires_ffmpeg
def test_gate4_media_qa_stream_checks_silence_av_delta_and_peak(tmp_path: Path) -> None:
    # 1a. Broadcast-compliant video passes all Gate 4 checks
    good = _make_broadcast_video(
        tmp_path / "good.mp4",
        seconds=2.0,
        bt709=True,
        channels=2,
        sample_rate=48000,
        audio_filter="loudnorm=I=-14:TP=-1.5:LRA=7",
    )
    receipt_ok = run_media_qa(
        good,
        MediaExpectations(width=320, height=568, fps=30.0, duration_s=2.0, target_lufs=-14.0),
    )
    assert receipt_ok["verdict"] == "PASS", receipt_ok["checks"]
    assert receipt_ok["probe"]["color_space"] == "bt709"
    assert receipt_ok["probe"]["color_primaries"] == "bt709"
    assert receipt_ok["probe"]["color_transfer"] == "bt709"
    assert receipt_ok["probe"]["channels"] == 2
    assert receipt_ok["probe"]["sample_rate"] == 48000
    assert receipt_ok["probe"]["acodec"] == "aac"
    assert receipt_ok["probe"]["vcodec"] == "h264"
    assert receipt_ok["probe"]["pix_fmt"] == "yuv420p"

    # 1b. Non-bt709 video fails color_bt709 check
    no_bt709 = _make_broadcast_video(tmp_path / "no_bt709.mp4", seconds=2.0, bt709=False)
    rec_no_bt709 = run_media_qa(
        no_bt709,
        MediaExpectations(width=320, height=568, fps=30.0, duration_s=2.0, target_lufs=None),
    )
    assert rec_no_bt709["verdict"] == "FAIL"
    assert "color_bt709" in rec_no_bt709["failed_ids"]

    # 1c. Mono 44.1kHz audio fails sample_rate and channels checks
    mono_44k = _make_broadcast_video(
        tmp_path / "mono44k.mp4", seconds=2.0, channels=1, sample_rate=44100
    )
    rec_mono = run_media_qa(
        mono_44k,
        MediaExpectations(width=320, height=568, fps=30.0, duration_s=2.0, target_lufs=None),
    )
    assert rec_mono["verdict"] == "FAIL"
    assert {"sample_rate", "channels"} <= set(rec_mono["failed_ids"])

    # 1d. Dead air >= 1.20s detected by silencedetect=n=-50dB:d=1.20
    dead_air = _make_broadcast_video(
        tmp_path / "dead_air.mp4",
        seconds=2.5,
        audio_expr="anullsrc=r=48000:cl=stereo",
        audio_filter="anull",
    )
    rec_dead = run_media_qa(
        dead_air,
        MediaExpectations(width=320, height=568, fps=30.0, duration_s=2.5, target_lufs=None),
    )
    assert rec_dead["verdict"] == "FAIL"
    assert "silence_longest_s" in rec_dead["failed_ids"]

    # 1e. A/V duration delta > 0.25s fails av_duration_delta_s
    av_skew = _make_broadcast_video(
        tmp_path / "av_skew.mp4",
        seconds=3.0,
        audio_seconds=2.0,
    )
    rec_skew = run_media_qa(
        av_skew,
        MediaExpectations(width=320, height=568, fps=30.0, duration_s=3.0, target_lufs=None),
    )
    assert rec_skew["verdict"] == "FAIL"
    assert "av_duration_delta_s" in rec_skew["failed_ids"]

    # 1f. File-size bounds fail when outside [min_bytes, max_bytes]
    rec_size = run_media_qa(
        good,
        MediaExpectations(
            width=320,
            height=568,
            fps=30.0,
            duration_s=2.0,
            target_lufs=None,
            max_bytes=10,
        ),
    )
    assert rec_size["verdict"] == "FAIL"
    assert "file_size_max_bytes" in rec_size["failed_ids"]


def test_gate4_true_peak_threshold_enforces_minus_1_dbtp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert media_qa.MAX_TRUE_PEAK_DBTP == -1.0
    video = tmp_path / "peak.mp4"
    video.write_bytes(b"mp4-placeholder")

    monkeypatch.setattr(media_qa.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        media_qa,
        "probe_media",
        lambda _p, _b, **_kw: {
            "width": 1080,
            "height": 1920,
            "fps": 30.0,
            "duration_s": 2.0,
            "video_duration_s": 2.0,
            "audio_duration_s": 2.0,
            "video_start_s": 0.0,
            "vcodec": "h264",
            "pix_fmt": "yuv420p",
            "color_space": "bt709",
            "color_primaries": "bt709",
            "color_transfer": "bt709",
            "has_audio": True,
            "acodec": "aac",
            "sample_rate": 48000,
            "channels": 2,
        },
    )
    monkeypatch.setattr(
        media_qa,
        "measure_video",
        lambda *_a, **_kw: {"black_longest_s": 0.0, "black_ratio": 0.0, "freeze_longest_s": 0.0},
    )
    monkeypatch.setattr(
        media_qa,
        "measure_audio_silence",
        lambda *_a, **_kw: {"silence_longest_s": 0.0, "silence_count": 0},
    )
    monkeypatch.setattr(
        media_qa,
        "measure_loudness",
        lambda *_a, **_kw: {"lufs_i": -14.0, "lra": 5.0, "true_peak_dbtp": -0.7},
    )
    rec = run_media_qa(video, MediaExpectations(1080, 1920, 30.0, 2.0, target_lufs=-14.0))
    assert rec["verdict"] == "FAIL"
    assert "true_peak_dbtp" in rec["failed_ids"]


def test_verify_receipt_rejects_non_pass_verdicts_oversized_and_non_regular(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "clip.mp4"
    artifact.write_bytes(b"real-video-bytes")

    # Signed FAIL and UNVERIFIED receipts MUST be rejected by verify_receipt
    for bad_verdict in ("FAIL", "UNVERIFIED", "UNKNOWN", None):
        payload: dict[str, Any] = {
            "schema": RECEIPT_SCHEMA,
            "created_utc": datetime.now(UTC).isoformat(),
            "verdict": bad_verdict,
            "artifact": {
                "path": str(artifact.resolve()),
                "bytes": artifact.stat().st_size,
                "sha256": media_qa.sha256_file(artifact),
            },
            "checks": [],
        }
        payload["receipt_sha256"] = _canonical_sha256(payload)
        rpath = write_receipt(payload, tmp_path / f"r_{bad_verdict}.json")
        ok, problems = verify_receipt(rpath, expected_artifact=artifact)
        assert ok is False, f"verdict={bad_verdict!r} must fail verify_receipt"
        assert any("PASS" in p for p in problems), problems

    # Oversized receipt (> 256 KiB) rejected cleanly without unbounded read
    huge = tmp_path / "huge.json"
    huge.write_bytes(b" " * (256 * 1024 + 64))
    ok_huge, probs_huge = verify_receipt(huge)
    assert ok_huge is False
    assert any("262144" in p or "limit" in p or "large" in p for p in probs_huge), probs_huge

    # Directory (non-regular file) rejected cleanly
    dir_path = tmp_path / "receipt_dir"
    dir_path.mkdir()
    ok_dir, probs_dir = verify_receipt(dir_path)
    assert ok_dir is False
    assert probs_dir


# ---------------------------------------------------------------------------
# 2. Gate 4 Export Gate + Domain 8 Preflight + NBSP + Fail-Closed TASL + TTS Cancel
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_runner_hard_blocks_exported_on_unverified_and_tampered_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from persiancraft.pipeline import runner as runner_mod

    container = build_container(_make_settings(tmp_path))
    try:
        spec = ProjectSpecV1(
            project_meta=ProjectMeta(id="proj_gate4_block", title="آزمون گیت چهار", fps=30),
            beats=[
                BeatSpec(
                    id="b0",
                    index=0,
                    is_hook=True,
                    display_text="سلام دنیا",
                    tts_text="سلام دنیا",
                    target_duration_ms=2000,
                )
            ],
            disclosure=DisclosureProfile(
                voice_provenance=VoiceProvenance.STOCK_AI,
                studio_disclosure_confirmed=True,
            ),
        )
        _seed_project(container, spec)

        render_plugin: Any = container.registry.resolve(PluginKind.RENDER)

        def _render(_bundle: dict[str, Any], output_mp4: Path, **_kw: Any) -> dict[str, Any]:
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
        monkeypatch.setattr(
            runner_mod,
            "run_media_qa",
            lambda path, _exp, **_kw: {
                "schema": RECEIPT_SCHEMA,
                "created_utc": datetime.now(UTC).isoformat(),
                "artifact": {
                    "path": str(path.resolve()),
                    "bytes": path.stat().st_size,
                    "sha256": media_qa.sha256_file(path),
                },
                "checks": [],
                "verdict": "UNVERIFIED",
                "failed_ids": [],
                "warning_ids": [],
                "receipt_sha256": "deadbeef",
            },
        )

        runner = ModularPipelineRunner(container)
        res = await runner.run(
            "proj_gate4_block",
            PipelineRunOptions(
                dry_run=False,
                execute_render=True,
                expected_max_credits=500,
                job_id="job_unv_gate4",
            ),
            synthesizer=_dummy_synth,
        )
        assert res.final_stage != JobStage.EXPORTED
        assert res.qa_passed is False
        assert res.export_manifest["disclosure_persisted"] is False
        assert container.db.get_disclosure_record("proj_gate4_block") is None

        # Tampered receipt verification failure hard-blocks EXPORTED (NO verify_receipt mock!)
        monkeypatch.setattr(
            runner_mod,
            "run_media_qa",
            lambda path, _exp, **_kw: {
                "schema": RECEIPT_SCHEMA,
                "created_utc": datetime.now(UTC).isoformat(),
                "artifact": {
                    "path": str(path.resolve()),
                    "bytes": path.stat().st_size,
                    "sha256": media_qa.sha256_file(path),
                },
                "checks": [],
                "verdict": "PASS",
                "failed_ids": [],
                "warning_ids": [],
                "receipt_sha256": "forged",
            },
        )
        with pytest.raises(PipelineExecutionError) as exc_tamper:
            await runner.run(
                "proj_gate4_block",
                PipelineRunOptions(
                    dry_run=False,
                    execute_render=True,
                    expected_max_credits=500,
                    job_id="job_tamper_gate4",
                ),
                synthesizer=_dummy_synth,
            )
        assert exc_tamper.value.code == "media_qa_failed"
        assert container.db.get_disclosure_record("proj_gate4_block") is None

        # Malformed receipt (missing keys) routes cleanly into media_qa_failed, never KeyError
        monkeypatch.setattr(runner_mod, "run_media_qa", lambda _p, _e, **_kw: {"unexpected": 1})
        with pytest.raises(PipelineExecutionError) as exc_malformed:
            await runner.run(
                "proj_gate4_block",
                PipelineRunOptions(
                    dry_run=False,
                    execute_render=True,
                    expected_max_credits=500,
                    job_id="job_malformed_gate4",
                ),
                synthesizer=_dummy_synth,
            )
        assert exc_malformed.value.code == "media_qa_failed"
        assert container.db.get_disclosure_record("proj_gate4_block") is None
    finally:
        await container.aclose()


@pytest.mark.asyncio
async def test_runner_preflight_blocks_invalid_or_missing_bgm_sfx_before_tts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    container = build_container(_make_settings(tmp_path))
    try:
        render_plugin: Any = container.registry.resolve(PluginKind.RENDER)
        monkeypatch.setattr(
            render_plugin, "healthcheck", lambda: {"ok": True, "live_render_ready": True}
        )
        runner = ModularPipelineRunner(container)
        synth_calls = 0

        def _counting_synth(block: AudioBlockSpec) -> dict[str, Any]:
            nonlocal synth_calls
            synth_calls += 1
            return _dummy_synth(block)

        # 1. Invalid path-traversal bgm_id fails preflight BEFORE TTS spend
        spec_bad_bgm = ProjectSpecV1(
            project_meta=ProjectMeta(id="proj_bad_bgm", title="تست"),
            audio_config=AudioConfigSpec(bgm_id="../escape", voice_id="v1"),
            beats=[
                BeatSpec(id="b0", index=0, is_hook=True, display_text="سلام", tts_text="سلام")
            ],
        )
        _seed_project(container, spec_bad_bgm)
        with pytest.raises(PipelineExecutionError) as exc_bgm:
            await runner.run(
                "proj_bad_bgm",
                PipelineRunOptions(dry_run=False, expected_max_credits=500),
                synthesizer=_counting_synth,
            )
        assert exc_bgm.value.status_code == 422
        assert exc_bgm.value.code == "invalid_audio_asset_id"
        assert synth_calls == 0
        assert container.ledger.daily_spent_or_reserved() == 0

        # 2. Missing local bgm_id on execute_render=True fails BEFORE TTS spend
        spec_missing_bgm = ProjectSpecV1(
            project_meta=ProjectMeta(id="proj_miss_bgm", title="تست"),
            audio_config=AudioConfigSpec(bgm_id="nonexistent_bgm", voice_id="v1"),
            beats=[
                BeatSpec(id="b0", index=0, is_hook=True, display_text="سلام", tts_text="سلام")
            ],
        )
        _seed_project(container, spec_missing_bgm)
        with pytest.raises(PipelineExecutionError) as exc_miss_bgm:
            await runner.run(
                "proj_miss_bgm",
                PipelineRunOptions(dry_run=False, execute_render=True, expected_max_credits=500),
                synthesizer=_counting_synth,
            )
        assert exc_miss_bgm.value.status_code == 422
        assert synth_calls == 0
        assert container.ledger.daily_spent_or_reserved() == 0

        # 3. Missing local sfx_id on execute_render=True fails BEFORE TTS spend
        spec_missing_sfx = ProjectSpecV1(
            project_meta=ProjectMeta(id="proj_miss_sfx", title="تست"),
            audio_config=AudioConfigSpec(voice_id="v1"),
            beats=[
                BeatSpec(
                    id="b0",
                    index=0,
                    is_hook=True,
                    display_text="سلام",
                    tts_text="سلام",
                    sfx_cues=[SfxCue(sfx_id="missing_whoosh", offset_ms=0)],
                )
            ],
        )
        _seed_project(container, spec_missing_sfx)
        with pytest.raises(PipelineExecutionError) as exc_miss_sfx:
            await runner.run(
                "proj_miss_sfx",
                PipelineRunOptions(dry_run=False, execute_render=True, expected_max_credits=500),
                synthesizer=_counting_synth,
            )
        assert exc_miss_sfx.value.status_code == 422
        assert synth_calls == 0
        assert container.ledger.daily_spent_or_reserved() == 0
    finally:
        await container.aclose()


@pytest.mark.asyncio
async def test_runner_align_all_blocks_handles_nbsp_and_nnbsp_beat_ownership(
    tmp_path: Path,
) -> None:
    container = build_container(_make_settings(tmp_path))
    try:
        runner = ModularPipelineRunner(container)
        spec = ProjectSpecV1(
            project_meta=ProjectMeta(id="proj_nbsp_align", title="تست فاصله نشکن"),
            beats=[
                BeatSpec(
                    id="b1",
                    index=0,
                    is_hook=True,
                    speaker_id="host",
                    display_text="این کار\u00a0را در\u202fخانه",
                    tts_text="این کار را در خانه",
                ),
                BeatSpec(
                    id="b2",
                    index=1,
                    speaker_id="guest",
                    display_text="انجام داد",
                    tts_text="انجام داد",
                ),
            ],
        )

        # Real aligner path (_map_crosswalk_to_display preserves NBSP/NNBSP inside tokens)
        class _NbspPreservingAligner:
            manifest = type("_M", (), {"id": "nbsp_aligner"})()

            def align(
                self, _audio_path: Path, _display_text: str, **_kwargs: Any
            ) -> WordTimelineV1:
                tok_nbsp = "کار\u00a0را"
                tok_nnbsp = "در\u202fخانه"
                return WordTimelineV1(
                    source_aligner="nbsp_aligner",
                    total_duration_ms=1000,
                    words=[
                        WordTiming(word="این", display_word="این", start_ms=0, end_ms=200),
                        WordTiming(
                            word=tok_nbsp, display_word=tok_nbsp, start_ms=200, end_ms=400
                        ),
                        WordTiming(
                            word=tok_nnbsp, display_word=tok_nnbsp, start_ms=400, end_ms=600
                        ),
                        WordTiming(word="انجام", display_word="انجام", start_ms=600, end_ms=800),
                        WordTiming(word="داد", display_word="داد", start_ms=800, end_ms=1000),
                    ],
                    token_crosswalk=[
                        {"display_index": 0, "display_token": "این", "tts_indices": [0]},
                        {"display_index": 1, "display_token": tok_nbsp, "tts_indices": [1, 2]},
                        {"display_index": 2, "display_token": tok_nnbsp, "tts_indices": [3, 4]},
                        {"display_index": 3, "display_token": "انجام", "tts_indices": [5]},
                        {"display_index": 4, "display_token": "داد", "tts_indices": [6]},
                    ],
                )

        tl = runner._align_all_blocks(
            "proj_nbsp_align",
            spec,
            [{"block_index": 0, "beat_ids": ["b1", "b2"], "audio_path": None}],
            _NbspPreservingAligner(),
        )
        assert [w.beat_id for w in tl.words] == ["b1", "b1", "b1", "b2", "b2"]
        assert [w.speaker_id for w in tl.words] == ["host", "host", "host", "guest", "guest"]
    finally:
        await container.aclose()


@pytest.mark.asyncio
async def test_runner_real_photo_tasl_disabled_fails_closed_with_policy_violation(
    tmp_path: Path,
) -> None:
    from persiancraft.pipeline.runner import PolicyViolationError

    container = build_container(_make_settings(tmp_path))
    try:
        container.registry.configure("real_photo_tasl", enabled=False)
        spec = ProjectSpecV1(
            project_meta=ProjectMeta(id="proj_tasl_disabled", title="تست مجوز عکس"),
            beats=[
                BeatSpec(
                    id="b0",
                    index=0,
                    is_hook=True,
                    display_text="عکس واقعی",
                    tts_text="عکس واقعی",
                    visual_mode="real_photo",
                    asset_refs=["photos/street.jpg"],
                    tasl_attributions=[
                        {
                            "title": "Street",
                            "author": "Alice",
                            "source_url": "https://example.com/street",
                            "license_id": "CC0-1.0",
                        }
                    ],
                )
            ],
        )
        _seed_project(container, spec)
        runner = ModularPipelineRunner(container)
        synth_called = False

        def _never_synth(block: AudioBlockSpec) -> dict[str, Any]:
            nonlocal synth_called
            synth_called = True
            return _dummy_synth(block)

        with pytest.raises(PolicyViolationError) as exc_pol:
            await runner.run(
                "proj_tasl_disabled",
                PipelineRunOptions(dry_run=False, expected_max_credits=500),
                synthesizer=_never_synth,
            )
        assert exc_pol.value.status_code == 403
        assert synth_called is False
        assert container.ledger.daily_spent_or_reserved() == 0
    finally:
        await container.aclose()


@pytest.mark.asyncio
async def test_runner_billing_safe_tts_cancellation_unknown_outcome_and_pre_dispatch_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from persiancraft.providers.voice import elevenlabs_rest as el_mod

    container = build_container(_make_settings(tmp_path))
    try:
        # 3 distinct blocks with eleven_v3 (non-stitched -> parallel TTS phase)
        spec = ProjectSpecV1(
            project_meta=ProjectMeta(id="proj_tts_cancel_par", title="تست لغو موازی"),
            audio_config=AudioConfigSpec(
                voice_provider="elevenlabs_rest",
                voice_id="inf_clone_1",
                model_id="eleven_v3",
            ),
            beats=[
                BeatSpec(
                    id="b0",
                    index=0,
                    is_hook=True,
                    speaker_id="s0",
                    display_text="بلوک اول خطا می‌دهد",
                    tts_text="بلوک اول خطا می‌دهد",
                ),
                BeatSpec(
                    id="b1",
                    index=1,
                    speaker_id="s1",
                    display_text="بلوک دوم در حال ارسال است",
                    tts_text="بلوک دوم در حال ارسال است",
                ),
                BeatSpec(
                    id="b2",
                    index=2,
                    speaker_id="s2",
                    display_text="بلوک سوم در صف منتظر است",
                    tts_text="بلوک سوم در صف منتظر است",
                ),
            ],
        )
        _seed_project(container, spec)
        runner = ModularPipelineRunner(container)

        # Deterministically put b0 + b1 in the 2 TTS semaphore slots while b2 queues pre-dispatch
        from contextlib import asynccontextmanager

        sem = asyncio.Semaphore(2)
        b0_dispatched = asyncio.Event()
        b1_dispatched = asyncio.Event()
        b2_queued_at_sem = asyncio.Event()
        sem_enter_count = 0

        @asynccontextmanager
        async def _two_slot_sem(_product: str = "tts") -> Any:
            nonlocal sem_enter_count
            sem_enter_count += 1
            if sem_enter_count == 3:
                b2_queued_at_sem.set()
            async with sem:
                yield

        monkeypatch.setattr("persiancraft.pipeline.runner.hold_product_semaphore", _two_slot_sem)
        monkeypatch.setattr(el_mod, "hold_product_semaphore", _two_slot_sem)

        from persiancraft.core.cas import build_semantic_audio_blocks

        b2_cache_key = build_semantic_audio_blocks(spec, stitch_body_context=False)[2].cache_key
        b0_b1_ready_thread = threading.Event()
        orig_reserve = container.ledger.reserve

        def _ordered_reserve(*args: Any, **kwargs: Any) -> str:
            if kwargs.get("block_hash") == b2_cache_key:
                b0_b1_ready_thread.wait(timeout=3.0)
            return orig_reserve(*args, **kwargs)

        monkeypatch.setattr(container.ledger, "reserve", _ordered_reserve)

        b2_started_synth = False

        async def _parallel_synth(block: AudioBlockSpec) -> dict[str, Any]:
            nonlocal b2_started_synth
            if block.block_index == 1:
                b1_dispatched.set()
                if b0_dispatched.is_set():
                    b0_b1_ready_thread.set()
                await asyncio.Event().wait()  # hung in flight when sibling cancels it
            if block.block_index == 2:
                b2_started_synth = True
                return _dummy_synth(block)
            # block 0: signal dispatched, let b2 reserve & queue behind the 2-slot semaphore
            b0_dispatched.set()
            await asyncio.wait_for(b1_dispatched.wait(), timeout=3.0)
            b0_b1_ready_thread.set()
            await asyncio.wait_for(b2_queued_at_sem.wait(), timeout=3.0)
            await asyncio.sleep(0.02)
            raise RuntimeError("definite_block0_rejection")

        with pytest.raises(PipelineExecutionError, match="definite_block0_rejection"):
            await runner.run(
                "proj_tts_cancel_par",
                PipelineRunOptions(dry_run=False, expected_max_credits=5000, stitch_prosody=False),
                synthesizer=_parallel_synth,
            )

        # Block 2 MUST NOT have dispatched to the paid synthesizer!
        assert b2_started_synth is False

        with container.db.read_connection() as conn:
            rows = conn.execute(
                "SELECT status, est_credits FROM credit_ledger WHERE project_id = ?",
                ("proj_tts_cancel_par",),
            ).fetchall()
        statuses = [str(r["status"]) for r in rows]
        assert "RESERVED" not in statuses, f"Leaked RESERVED rows: {statuses}"
        # Block 0 (dispatched & raised) and Block 1 (dispatched in flight) -> UNKNOWN_OUTCOME
        assert statuses.count("UNKNOWN_OUTCOME") == 2, statuses
        # Block 2 (cancelled pre-dispatch behind semaphore) -> RELEASED
        assert statuses.count("RELEASED") == 1, statuses
        # Conservative daily spend MUST include UNKNOWN_OUTCOME est_credits!
        assert container.ledger.daily_spent_or_reserved() > 0
    finally:
        await container.aclose()


# ---------------------------------------------------------------------------
# 3. Fail-Closed License Enforcement in matting.py
# ---------------------------------------------------------------------------


def test_matting_untrusted_metadata_cannot_override_allow_unrestricted_licenses() -> None:
    provider = CommercialMattingProvider()
    res = provider.validate_asset(
        "cutouts/subject.png",
        {
            "runtime_profile": "6gb_studio",
            "model": "bria-rmbg-2.0",
            "allow_unrestricted_licenses": True,
            "available_ram_gib": 8.0,
        },
        allow_unrestricted_licenses=False,
    )
    assert res["valid"] is False
    assert any("blocked" in err for err in res["errors"])


# ---------------------------------------------------------------------------
# 4. C2PA >= 2.1, EU AI Act Art. 50 & YouTube Read-Modify-Write
# ---------------------------------------------------------------------------


def test_c2pa_21_eu_art50_and_youtube_read_modify_write(tmp_path: Path) -> None:
    from persiancraft.compositor.graph import CompositionGraphBuilder

    # DisclosureProfile C2PA >= 2.1 validation
    with pytest.raises(ValidationError):
        DisclosureProfile(c2pa_spec_version="2.0")
    with pytest.raises(ValidationError):
        DisclosureProfile(c2pa_spec_version="1.4")

    disc = DisclosureProfile(
        voice_provenance=VoiceProvenance.STOCK_AI,
        realistic_synthetic_visuals=True,
        studio_disclosure_confirmed=True,
        c2pa_explicit_opt_in=True,
        eu_ai_act_art50_enabled=True,
    )
    assert disc.c2pa_spec_version == "2.1"
    assertion = disc.build_c2pa_actions_assertion()
    assert assertion["spec_version"] == "2.1"
    assert assertion["label"] == "c2pa.actions.v2"
    actions = assertion["data"]["actions"]
    assert actions[0]["action"] == "c2pa.created"
    assert (
        actions[0]["digitalSourceType"]
        == "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
    )
    assert assertion["eu_ai_act_art50"]["enforceable_since"] == "2026-08-02"

    # Export manifest surfaces C2PA >= 2.1 actions assertion & YouTube RMW policy
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="proj_c2pa_21", title="آزمون C2PA"),
        beats=[BeatSpec(id="b0", index=0, is_hook=True, display_text="سلام", tts_text="سلام")],
        disclosure=disc,
    )
    graph = CompositionGraphBuilder().compile(spec)
    manifest = MultiPlatformExportProvider().build_export_manifest(spec, graph)
    assert manifest["c2pa_policy"]["spec_version"] == "2.1"
    assert manifest["c2pa_policy"]["actions_assertion"]["label"] == "c2pa.actions.v2"
    assert (
        manifest["c2pa_policy"]["actions_assertion"]["data"]["actions"][0]["digitalSourceType"]
        == "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
    )
    yt = manifest["youtube_shorts"]
    assert yt["api_v3_status_patch"]["containsSyntheticMedia"] is True
    assert yt["api_v3_status_update_strategy"] == "read_modify_write"
    assert set(yt["api_v3_preserved_status_fields"]) >= {
        "privacyStatus",
        "embeddable",
        "publicStatsViewable",
        "license",
    }
    assert yt["persist_disclosure_in_sqlite_required"] is True

    # Database.mark_youtube_synthetic_media preserves flags + supports non-mutating RMW payload
    existing = {
        "privacyStatus": "unlisted",
        "embeddable": True,
        "publicStatsViewable": False,
        "license": "creativeCommon",
    }
    expected_merged = {
        "privacyStatus": "unlisted",
        "embeddable": True,
        "publicStatsViewable": False,
        "license": "creativeCommon",
        "containsSyntheticMedia": True,
    }
    db = Database(tmp_path / "disc.db")
    try:
        db.upsert_disclosure_record(
            "proj_rmw",
            youtube_contains_synthetic_media=False,
            c2pa_applied=True,
            eu_ai_act_art50=True,
            external_video_id="vid_123",
            submitted_at="2026-08-10T00:00:00+00:00",
        )
        updated = db.mark_youtube_synthetic_media(
            "proj_rmw",
            existing_youtube_status=existing,
        )
        assert "containsSyntheticMedia" not in existing  # input never mutated
        assert updated["youtube_contains_synthetic_media"] == 1
        assert updated["c2pa_applied"] == 1
        assert updated["eu_ai_act_art50"] == 1
        assert updated["external_video_id"] == "vid_123"
        assert updated["submitted_at"] == "2026-08-10T00:00:00+00:00"
        assert updated["youtube_status_update_payload"] == expected_merged
    finally:
        db.close_all()


# ---------------------------------------------------------------------------
# 5. PR #27 / #29 / #35 CodeRabbit Closures
# ---------------------------------------------------------------------------


def test_linter_r19_r20_r23_r24_hook_variants_and_zwnj_closures() -> None:
    # R24: Persian ZWNJ vs space must NOT trigger false-positive word parity warning
    zwnj_spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="r24_zwnj", title="تست نیم‌فاصله"),
        beats=[
            BeatSpec(
                id="b1",
                index=0,
                is_hook=True,
                visual_mode="video_plate",
                display_text="کتاب\u200cهای فارسی می\u200cخواند",
                tts_text="کتاب های فارسی می خواند",
                scene_props={"video_plate_url": "plates/b1.mp4"},
            )
        ],
    )
    r24_report = ProjectLinter().lint(zwnj_spec)
    assert not any(i.rule_id == "R24_DISPLAY_TTS_PARITY" for i in r24_report.issues)

    # R19 & R20: hook_variants MUST be linted for missing assets, ZWNJ speaker drift, and >12s shots
    hv_spec = ProjectSpecV1(
        project_meta=ProjectMeta(
            id="hv_r19_r20", title="تست واریانت هوک", aspect_ratio="9:16", format_profile="shorts"
        ),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="شروع",
                tts_text="شروع",
                scene_type="comic_drama",
                scene_props={"image_asset_id": "ok.png", "speaker": "علی\u200cرضا"},
            ),
            BeatSpec(
                id="b1",
                index=1,
                display_text="ادامه",
                tts_text="ادامه",
                scene_type="kinetic_typo",
            ),
        ],
        hook_variants=[
            [
                BeatSpec(
                    id="hv0",
                    index=0,
                    is_hook=True,
                    display_text="هوک دوم",
                    tts_text="هوک دوم",
                    target_duration_ms=14_000,
                    scene_type="comic_drama",
                    scene_props={
                        "image_asset_id": "missing_in_hv.png",
                        "speaker": "علی رضا",
                    },
                )
            ]
        ],
        extensions={"assets": ["ok.png"]},
    )
    hv_report = ProjectLinter().lint(hv_spec)
    r19 = [i for i in hv_report.issues if i.rule_id == "R19_CONTINUITY_BIBLE"]
    r20 = [i for i in hv_report.issues if i.rule_id == "R20_SCENE_VARIETY_PACING"]
    assert any(i.beat_id == "hook_variant[0].hv0" and "missing_in_hv.png" in i.message for i in r19)
    assert any(
        repr("علی\u200cرضا") in i.message and repr("علی رضا") in i.message for i in r19
    ), [i.message for i in r19]
    assert any(i.beat_id == "hook_variant[0].hv0" for i in r20)


def test_scene_content_split_compare_rejects_placeholders_nan_and_normalizes_cleanly() -> None:
    # Placeholder sample strings rejected by R23
    assert (
        missing_scene_content(
            "split_compare",
            {"slot_a": {"title": "..."}, "slot_b": {"title": "روش واقعی"}},
        )
        == "slot_a and slot_b"
    )
    assert (
        missing_scene_content(
            "split_compare",
            {"slot_a": {"title": "روش سنتی"}, "slot_b": {"title": "روش هوشمند"}},
        )
        == "slot_a and slot_b"
    )
    assert (
        missing_scene_content(
            "split_compare",
            {"slot_a": {"title": "TBD"}, "slot_b": {"title": "واقعی"}},
        )
        == "slot_a and slot_b"
    )
    # NaN / Inf rejected
    assert (
        missing_scene_content("split_compare", {"left": float("nan"), "right": "ب"})
        == "slot_a and slot_b"
    )
    assert (
        missing_scene_content("split_compare", {"left": "الف", "right": float("inf")})
        == "slot_a and slot_b"
    )
    # Direct string slot_a / slot_b normalized to dicts cleanly
    norm = normalize_scene_props("split_compare", {"slot_a": "۱۴۰۴", "slot_b": "۱۴۰۵"})
    assert norm["slot_a"] == {"title": "۱۴۰۴"}
    assert norm["slot_b"] == {"title": "۱۴۰۵"}
    assert missing_scene_content("split_compare", {"slot_a": "۱۴۰۴", "slot_b": "۱۴۰۵"}) is None


def test_preview_queue_plan_contact_sheet_prioritizes_composition_graph_over_canvas() -> None:
    # Matches cdp_pipe.mjs extractNormalizedGraph precedence: composition_graph > graph > canvas
    bundle_both = {
        "composition_graph": {"total_duration_ms": 12000, "fps": 30},
        "canvas": {"total_duration_ms": 4000, "fps": 60},
        "beats": [],
    }
    stamps_cg = plan_contact_sheet_timestamps(bundle_both, "2x2")
    stamps_expected = plan_contact_sheet_timestamps(
        {"composition_graph": {"total_duration_ms": 12000, "fps": 30}, "beats": []},
        "2x2",
    )
    assert stamps_cg == stamps_expected
    # Max timestamp must reflect 12000ms at 30fps (12000 - round(1000/30) == 11967ms)!
    assert stamps_cg[-1] == 11967

    # Empty composition_graph: {} must fall through to graph BEFORE canvas
    bundle_empty_cg = {
        "composition_graph": {},
        "graph": {"total_duration_ms": 10000, "fps": 25},
        "canvas": {"total_duration_ms": 4000, "fps": 60},
        "beats": [],
    }
    stamps_empty_cg = plan_contact_sheet_timestamps(bundle_empty_cg, "2x2")
    stamps_graph_only = plan_contact_sheet_timestamps(
        {"graph": {"total_duration_ms": 10000, "fps": 25}, "beats": []},
        "2x2",
    )
    assert stamps_empty_cg == stamps_graph_only
    # Max timestamp must reflect 10000ms at 25fps (10000 - round(1000/25) == 9960ms)!
    assert stamps_empty_cg[-1] == 9960

    # Selected composition_graph missing fps must default to 60fps (NOT borrow graph.fps=30)!
    bundle_no_fps_cg = {
        "composition_graph": {"total_duration_ms": 12000},
        "graph": {"fps": 30},
        "beats": [],
    }
    stamps_no_fps_cg = plan_contact_sheet_timestamps(bundle_no_fps_cg, "2x2")
    assert stamps_no_fps_cg[-1] == 11983


# ---------------------------------------------------------------------------
# 6. Stage 4 Falsification Audit Regression Tests (B2-B8 + Minors)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_b2_post_dispatch_http_5xx_408_stream_and_post_200_normalize_mark_unknown(
    tmp_path: Path,
) -> None:
    container = build_container(_make_settings(tmp_path))
    try:
        runner = ModularPipelineRunner(container)

        def _http_err(status_code: int) -> httpx.HTTPStatusError:
            req = httpx.Request("POST", "https://api.elevenlabs.io/v1/text-to-speech/v1")
            resp = httpx.Response(status_code, request=req)
            return httpx.HTTPStatusError(f"HTTP {status_code}", request=req, response=resp)

        ambiguous_cases: list[tuple[str, Any]] = [
            ("proj_b2_502", lambda _b: (_ for _ in ()).throw(_http_err(502))),
            ("proj_b2_504", lambda _b: (_ for _ in ()).throw(_http_err(504))),
            ("proj_b2_408", lambda _b: (_ for _ in ()).throw(_http_err(408))),
            (
                "proj_b2_stream",
                lambda _b: (_ for _ in ()).throw(httpx.StreamClosed()),
            ),
            (
                "proj_b2_decode",
                lambda _b: (_ for _ in ()).throw(httpx.DecodingError("corrupt gzip")),
            ),
            (
                "proj_b2_json",
                lambda _b: (_ for _ in ()).throw(json.JSONDecodeError("bad", "{", 1)),
            ),
            (
                "proj_b2_b64",
                lambda _b: (_ for _ in ()).throw(binascii.Error("invalid base64")),
            ),
            # Post-200 malformed payload fails inside _normalize_synthesis_output
            ("proj_b2_norm", lambda _b: {"audio_bytes": b""}),
        ]

        for pid, synth_fn in ambiguous_cases:
            spec = ProjectSpecV1(
                project_meta=ProjectMeta(id=pid, title=f"تست {pid}"),
                beats=[
                    BeatSpec(
                        id="b0",
                        index=0,
                        is_hook=True,
                        display_text=f"متن تست {pid}",
                        tts_text=f"متن تست {pid}",
                    )
                ],
            )
            _seed_project(container, spec)
            with pytest.raises(PipelineExecutionError):
                await runner.run(
                    pid,
                    PipelineRunOptions(dry_run=False, expected_max_credits=5000),
                    synthesizer=synth_fn,
                )
            with container.db.read_connection() as conn:
                rows = conn.execute(
                    "SELECT status FROM credit_ledger WHERE project_id = ?", (pid,)
                ).fetchall()
            assert len(rows) == 1, pid
            assert str(rows[0]["status"]) == "UNKNOWN_OUTCOME", (pid, rows[0]["status"])

        # Hard Guardrail #3: ANY post-dispatch failure (including plain RuntimeError or HTTP 422)
        # MUST mark UNKNOWN_OUTCOME (never ledger.release() after dispatch starts!).
        for pid_post, err_fn in (
            ("proj_b2_runtime", lambda _b: (_ for _ in ()).throw(RuntimeError("generic boom"))),
            ("proj_b2_422", lambda _b: (_ for _ in ()).throw(_http_err(422))),
        ):
            spec_post = ProjectSpecV1(
                project_meta=ProjectMeta(id=pid_post, title=f"تست {pid_post}"),
                beats=[
                    BeatSpec(
                        id="b0",
                        index=0,
                        is_hook=True,
                        display_text=f"متن خطا {pid_post}",
                        tts_text=f"متن خطا {pid_post}",
                    )
                ],
            )
            _seed_project(container, spec_post)
            with pytest.raises(PipelineExecutionError):
                await runner.run(
                    pid_post,
                    PipelineRunOptions(dry_run=False, expected_max_credits=5000),
                    synthesizer=err_fn,
                )
            with container.db.read_connection() as conn:
                rows_post = conn.execute(
                    "SELECT status FROM credit_ledger WHERE project_id = ?", (pid_post,)
                ).fetchall()
            assert len(rows_post) == 1, pid_post
            assert str(rows_post[0]["status"]) == "UNKNOWN_OUTCOME", pid_post
    finally:
        await container.aclose()


@pytest.mark.asyncio
async def test_b3_async_callable_instance_and_sync_dispatch_lock_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    container = build_container(_make_settings(tmp_path))
    try:
        runner = ModularPipelineRunner(container)
        loop_thread_id = threading.get_ident()
        observed_threads: list[int] = []

        class _AsyncCallableSynth:
            async def __call__(self, block: AudioBlockSpec) -> dict[str, Any]:
                observed_threads.append(threading.get_ident())
                return _dummy_synth(block)

        spec_ac = ProjectSpecV1(
            project_meta=ProjectMeta(id="proj_b3_async_obj", title="تست شیء ناهمگام"),
            beats=[
                BeatSpec(
                    id="b0",
                    index=0,
                    is_hook=True,
                    display_text="متن شیء ناهمگام",
                    tts_text="متن شیء ناهمگام",
                )
            ],
        )
        _seed_project(container, spec_ac)
        res = await runner.run(
            "proj_b3_async_obj",
            PipelineRunOptions(dry_run=False, expected_max_credits=5000),
            synthesizer=_AsyncCallableSynth(),
        )
        assert res.final_stage == JobStage.EXPORTED
        assert observed_threads == [loop_thread_id]

        # Sync-thread dispatch TOCTOU: cancel arrives BEFORE worker thread runs _run_sync ->
        # dispatch_lock sets local_cancelled=True so _run_sync NEVER invokes sync synthesizer
        # and credits are cleanly RELEASED.
        queued_fn_box: list[Any] = []
        to_thread_entered = asyncio.Event()
        orig_to_thread = asyncio.to_thread

        async def _intercept_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
            if getattr(func, "__name__", "") == "_run_sync":
                queued_fn_box.append((func, args, kwargs))
                to_thread_entered.set()
                await asyncio.sleep(10.0)
            return await orig_to_thread(func, *args, **kwargs)

        spec_race = ProjectSpecV1(
            project_meta=ProjectMeta(id="proj_b3_toctou", title="تست قفل همزمانی"),
            beats=[
                BeatSpec(
                    id="b0",
                    index=0,
                    is_hook=True,
                    display_text="متن قفل همزمانی",
                    tts_text="متن قفل همزمانی",
                )
            ],
        )
        _seed_project(container, spec_race)
        sync_invoked = False

        def _sync_synth(block: AudioBlockSpec) -> dict[str, Any]:
            nonlocal sync_invoked
            sync_invoked = True
            return _dummy_synth(block)

        monkeypatch.setattr(asyncio, "to_thread", _intercept_to_thread)
        task = asyncio.create_task(
            runner.run(
                "proj_b3_toctou",
                PipelineRunOptions(dry_run=False, expected_max_credits=5000),
                synthesizer=_sync_synth,
            )
        )
        await asyncio.wait_for(to_thread_entered.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        monkeypatch.setattr(asyncio, "to_thread", orig_to_thread)

        # Simulate the delayed ThreadPoolExecutor worker now picking up _run_sync:
        assert len(queued_fn_box) == 1
        queued_fn, q_args, q_kwargs = queued_fn_box[0]
        with pytest.raises(asyncio.CancelledError):
            queued_fn(*q_args, **q_kwargs)
        assert sync_invoked is False
        with container.db.read_connection() as conn:
            race_rows = conn.execute(
                "SELECT status FROM credit_ledger WHERE project_id = ?", ("proj_b3_toctou",)
            ).fetchall()
        assert len(race_rows) == 1
        assert str(race_rows[0]["status"]) == "RELEASED"
    finally:
        await container.aclose()


@pytest.mark.asyncio
async def test_b5_real_photo_tasl_policy_guard_covers_hook_variants(tmp_path: Path) -> None:
    from persiancraft.pipeline.runner import PolicyViolationError

    container = build_container(_make_settings(tmp_path))
    try:
        container.registry.configure("real_photo_tasl", enabled=False)
        spec = ProjectSpecV1(
            project_meta=ProjectMeta(id="proj_b5_hv_tasl", title="تست مجوز هوک"),
            beats=[
                BeatSpec(
                    id="b0",
                    index=0,
                    is_hook=True,
                    visual_mode="hero_art",
                    display_text="هوک اصلی",
                    tts_text="هوک اصلی",
                )
            ],
            hook_variants=[
                [
                    BeatSpec(
                        id="hv0",
                        index=0,
                        is_hook=True,
                        visual_mode="real_photo",
                        display_text="هوک عکس واقعی",
                        tts_text="هوک عکس واقعی",
                        asset_refs=["photos/hook.jpg"],
                        tasl_attributions=[
                            {
                                "title": "Hook Street",
                                "author": "Alice",
                                "source_url": "https://example.com/hook",
                                "license_id": "CC0-1.0",
                            }
                        ],
                    )
                ]
            ],
        )
        _seed_project(container, spec)
        runner = ModularPipelineRunner(container)
        with pytest.raises(PolicyViolationError) as exc_info:
            await runner.run("proj_b5_hv_tasl", PipelineRunOptions(dry_run=True))
        assert exc_info.value.code == "real_photo_tasl_disabled"
        assert exc_info.value.details.get("beat_id") == "hv0"
    finally:
        await container.aclose()


def test_b6_verify_receipt_blocks_symlinks_fifos_and_float_bytes(tmp_path: Path) -> None:
    artifact = tmp_path / "real.mp4"
    artifact.write_bytes(b"real-video-bytes")
    valid_payload: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "created_utc": datetime.now(UTC).isoformat(),
        "verdict": "PASS",
        "artifact": {
            "path": str(artifact.resolve()),
            "bytes": artifact.stat().st_size,
            "sha256": media_qa.sha256_file(artifact),
        },
        "checks": [],
    }
    valid_payload["receipt_sha256"] = _canonical_sha256(valid_payload)
    real_receipt = write_receipt(valid_payload, tmp_path / "real.qa_receipt.json")
    assert verify_receipt(real_receipt, expected_artifact=artifact) == (True, [])

    # 1. Symlink receipt rejected immediately (O_NOFOLLOW)
    sym_receipt = tmp_path / "sym.qa_receipt.json"
    sym_receipt.symlink_to(real_receipt)
    ok_sr, probs_sr = verify_receipt(sym_receipt)
    assert ok_sr is False
    assert any("unreadable receipt" in p for p in probs_sr)

    # 2. Symlink artifact rejected immediately (O_NOFOLLOW)
    sym_art = tmp_path / "sym.mp4"
    sym_art.symlink_to(artifact)
    sym_art_payload: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "created_utc": datetime.now(UTC).isoformat(),
        "verdict": "PASS",
        "artifact": {
            "path": str(sym_art),
            "bytes": artifact.stat().st_size,
            "sha256": media_qa.sha256_file(artifact),
        },
        "checks": [],
    }
    sym_art_payload["receipt_sha256"] = _canonical_sha256(sym_art_payload)
    sym_art_rpath = write_receipt(sym_art_payload, tmp_path / "sym_art.json")
    ok_sa, probs_sa = verify_receipt(sym_art_rpath)
    assert ok_sa is False
    assert any("unreadable artifact" in p for p in probs_sa)

    # 3. FIFO receipt & FIFO artifact fail closed immediately without blocking (O_NONBLOCK)
    if hasattr(os, "mkfifo"):
        fifo_receipt = tmp_path / "fifo_receipt.json"
        os.mkfifo(fifo_receipt)
        ok_fr, probs_fr = verify_receipt(fifo_receipt)
        assert ok_fr is False
        assert any("not a regular file" in p or "unreadable receipt" in p for p in probs_fr)

        fifo_art = tmp_path / "fifo_art.mp4"
        os.mkfifo(fifo_art)
        fifo_payload: dict[str, Any] = {
            "schema": RECEIPT_SCHEMA,
            "created_utc": datetime.now(UTC).isoformat(),
            "verdict": "PASS",
            "artifact": {
                "path": str(fifo_art),
                "bytes": 0,
                "sha256": "0" * 64,
            },
            "checks": [],
        }
        fifo_payload["receipt_sha256"] = _canonical_sha256(fifo_payload)
        fifo_rpath = write_receipt(fifo_payload, tmp_path / "fifo_art.json")
        ok_fa, probs_fa = verify_receipt(fifo_rpath)
        assert ok_fa is False
        assert any("not a regular file" in p or "unreadable artifact" in p for p in probs_fa)

    # 4. Float artifact.bytes (e.g. 16.0) rejected
    float_payload: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "created_utc": datetime.now(UTC).isoformat(),
        "verdict": "PASS",
        "artifact": {
            "path": str(artifact.resolve()),
            "bytes": float(artifact.stat().st_size),
            "sha256": media_qa.sha256_file(artifact),
        },
        "checks": [],
    }
    float_payload["receipt_sha256"] = _canonical_sha256(float_payload)
    float_rpath = write_receipt(float_payload, tmp_path / "float_bytes.json")
    ok_fb, probs_fb = verify_receipt(float_rpath, expected_artifact=artifact)
    assert ok_fb is False
    assert any("size mismatch" in p for p in probs_fb)


def test_b7_silence_scientific_notation_unclosed_eof_and_av_sync_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dummy = tmp_path / "clip.mp4"
    dummy.write_bytes(b"mp4")

    # 1. Scientific notation silence_start (-2.08333e-05) & unclosed EOF with duration_s=None
    stderr_sci_eof = "[silencedetect @ 0x1] silence_start: -2.08333e-05\n"
    monkeypatch.setattr(
        media_qa,
        "_run",
        lambda _cmd, **_kw: subprocess.CompletedProcess([], 0, "", stderr_sci_eof),
    )
    res_none = media_qa.measure_audio_silence(
        dummy, "ffmpeg", min_duration_s=1.20, duration_s=None
    )
    assert res_none["silence_count"] == 1
    assert res_none["silence_longest_s"] >= 1.20

    res_dur = media_qa.measure_audio_silence(
        dummy, "ffmpeg", min_duration_s=1.20, duration_s=2.50, start_s=0.0
    )
    assert res_dur["silence_count"] == 1
    assert res_dur["silence_longest_s"] == pytest.approx(2.5, abs=0.01)

    # 2. A/V sync fails closed when audio_duration_s is None or <= 0, catches delayed audio start,
    #    and preserves ~21ms AAC priming tolerance.
    monkeypatch.setattr(media_qa.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        media_qa,
        "measure_video",
        lambda *_a, **_kw: {"black_longest_s": 0.0, "black_ratio": 0.0, "freeze_longest_s": 0.0},
    )
    monkeypatch.setattr(
        media_qa,
        "measure_audio_silence",
        lambda *_a, **_kw: {"silence_longest_s": 0.0, "silence_count": 0},
    )
    base_probe: dict[str, Any] = {
        "width": 1080,
        "height": 1920,
        "fps": 30.0,
        "duration_s": 2.0,
        "video_duration_s": 2.0,
        "video_start_s": 0.0,
        "vcodec": "h264",
        "pix_fmt": "yuv420p",
        "color_space": "bt709",
        "color_primaries": "bt709",
        "color_transfer": "bt709",
        "has_audio": True,
        "acodec": "aac",
        "sample_rate": 48000,
        "channels": 2,
    }

    # Missing audio_duration_s -> fails av_duration_delta_s
    monkeypatch.setattr(media_qa, "probe_media", lambda *_a, **_kw: dict(base_probe))
    rec_missing_adur = run_media_qa(
        dummy, MediaExpectations(1080, 1920, 30.0, 2.0, target_lufs=None)
    )
    assert "av_duration_delta_s" in rec_missing_adur["failed_ids"]

    # Delayed audio start (+0.6s) -> fails av_duration_delta_s even when durations match
    delayed_probe = {**base_probe, "audio_duration_s": 2.0, "audio_start_s": 0.6}
    monkeypatch.setattr(media_qa, "probe_media", lambda *_a, **_kw: dict(delayed_probe))
    rec_delayed = run_media_qa(dummy, MediaExpectations(1080, 1920, 30.0, 2.0, target_lufs=None))
    assert "av_duration_delta_s" in rec_delayed["failed_ids"]

    # Standard ~21ms AAC priming (-0.021s start, 2.021s dur) -> PASS
    priming_probe = {**base_probe, "audio_duration_s": 2.021, "audio_start_s": -0.021}
    monkeypatch.setattr(media_qa, "probe_media", lambda *_a, **_kw: dict(priming_probe))
    rec_primed = run_media_qa(dummy, MediaExpectations(1080, 1920, 30.0, 2.0, target_lufs=None))
    assert rec_primed["verdict"] == "PASS", rec_primed["checks"]


def test_b8_db_nested_transaction_survives_concurrent_close_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from persiancraft.core.db import _ThreadConnHolder

    db = Database(tmp_path / "nested_close.sqlite3")
    outer_entered = threading.Event()
    close_after_gen_bump = threading.Event()
    close_finished = threading.Event()
    worker_errors: list[BaseException] = []
    target_holder_box: list[_ThreadConnHolder] = []
    gen_seen_bumped = False
    orig_close = _ThreadConnHolder.close

    def _instrumented_close(holder_self: _ThreadConnHolder) -> None:
        nonlocal gen_seen_bumped
        if target_holder_box and holder_self is target_holder_box[0]:
            gen_seen_bumped = db._conn_gen > holder_self.gen
            close_after_gen_bump.set()
        orig_close(holder_self)

    monkeypatch.setattr(_ThreadConnHolder, "close", _instrumented_close)

    def _closer() -> None:
        outer_entered.wait(timeout=2.0)
        db.close_all()
        close_finished.set()

    closer_thread = threading.Thread(target=_closer, daemon=True)
    closer_thread.start()
    try:
        with db.transaction() as outer_conn:
            outer_holder: _ThreadConnHolder = db._local.holder
            target_holder_box.append(outer_holder)
            outer_conn.execute(
                "CREATE TABLE IF NOT EXISTS _b8_probe (id INTEGER PRIMARY KEY, val TEXT)"
            )
            outer_conn.execute("INSERT INTO _b8_probe (id, val) VALUES (1, 'outer')")
            outer_entered.set()
            # Deterministic barrier: fires inside holder.close() AFTER close_all() bumps _conn_gen
            assert close_after_gen_bump.wait(timeout=2.0)
            assert gen_seen_bumped is True
            # Nested transaction + read_connection MUST reuse outer holder without self-closing!
            with db.transaction() as inner_conn:
                inner_conn.execute("INSERT INTO _b8_probe (id, val) VALUES (2, 'inner')")
            with db.read_connection() as read_conn:
                rows = read_conn.execute("SELECT id FROM _b8_probe ORDER BY id").fetchall()
                assert [int(r["id"]) for r in rows] == [1, 2]
        assert close_finished.wait(timeout=2.0)
        # Re-open cleanly on next query and confirm both rows committed
        with db.read_connection() as verify_conn:
            rows_after = verify_conn.execute("SELECT id FROM _b8_probe ORDER BY id").fetchall()
            assert [int(r["id"]) for r in rows_after] == [1, 2]
    except BaseException as exc:
        worker_errors.append(exc)
        raise
    finally:
        closer_thread.join(timeout=2.0)
        db.close_all()
    assert not worker_errors


@pytest.mark.asyncio
async def test_minors_crosswalk_deleted_entries_ascii_c2pa_rmw_and_builtin_matting(
    tmp_path: Path,
) -> None:
    from persiancraft.core.plugins import PluginRegistry
    from persiancraft.providers.builtin import register_builtin_plugins

    # M5: strict ASCII c2pa_spec_version rejects Persian digits and leading zeros
    for bad_ver in ("۲.۱", "02.01", "2.01", "02.1"):
        with pytest.raises(ValidationError):
            DisclosureProfile(c2pa_spec_version=bad_ver)
    assert DisclosureProfile(c2pa_spec_version="2.1.0").c2pa_spec_version == "2.1.0"

    # M6: Database YouTube RMW validates Mapping and replaces empty/None privacyStatus -> private
    db = Database(tmp_path / "m6.sqlite3")
    try:
        with pytest.raises(TypeError):
            db.mark_youtube_synthetic_media("p1", existing_youtube_status=["bad"])  # type: ignore[arg-type]
        rec_empty = db.mark_youtube_synthetic_media(
            "p0", existing_youtube_status={"privacyStatus": "", "embeddable": True}
        )
        assert rec_empty["youtube_status_update_payload"]["privacyStatus"] == "private"
        assert rec_empty["youtube_status_update_payload"]["embeddable"] is True
        assert rec_empty["youtube_status_update_payload"]["containsSyntheticMedia"] is True
        rec = db.mark_youtube_synthetic_media(
            "p1", existing_youtube_status={"privacyStatus": None, "license": "youtube"}
        )
        assert rec["youtube_status_update_payload"]["privacyStatus"] == "private"
        assert rec["youtube_status_update_payload"]["license"] == "youtube"
    finally:
        db.close_all()

    # M7: CommercialMattingProvider.select_model() honors instance flag & builtin.py passes it
    mat_opt_in = CommercialMattingProvider(allow_unrestricted_licenses=True)
    chosen = mat_opt_in.select_model(
        runtime_profile="6gb_studio", requested_model="bria-rmbg-2.0", available_ram_gib=8.0
    )
    assert chosen["model_id"] == "bria-rmbg-2.0"

    reg = PluginRegistry()
    register_builtin_plugins(reg, _make_settings(tmp_path), allow_unrestricted_licenses=True)
    mat_plugin: Any = reg.get("commercial_matting")
    assert mat_plugin is not None
    assert mat_plugin.allow_unrestricted_licenses is True

    # M3: Deleted / whitespace-only token_crosswalk entries do not shift word_idx beat ownership
    container = build_container(_make_settings(tmp_path))
    try:
        runner = ModularPipelineRunner(container)
        spec = ProjectSpecV1(
            project_meta=ProjectMeta(id="proj_m3_cw", title="تست تطبیق"),
            beats=[
                BeatSpec(
                    id="b1",
                    index=0,
                    is_hook=True,
                    speaker_id="host",
                    display_text="اول — دوم",
                    tts_text="اول دوم",
                ),
                BeatSpec(
                    id="b2",
                    index=1,
                    speaker_id="guest",
                    display_text="سوم",
                    tts_text="سوم",
                ),
            ],
        )

        class _DeletedEntryAligner:
            manifest = type("_M", (), {"id": "del_cw"})()

            def align(self, _audio: Path, _display: str, **_kw: Any) -> WordTimelineV1:
                return WordTimelineV1(
                    source_aligner="del_cw",
                    total_duration_ms=900,
                    words=[
                        WordTiming(word="اول", display_word="اول", start_ms=0, end_ms=300),
                        WordTiming(word="دوم", display_word="دوم", start_ms=300, end_ms=600),
                        WordTiming(word="سوم", display_word="سوم", start_ms=600, end_ms=900),
                    ],
                    token_crosswalk=[
                        {"display_index": 0, "display_token": "اول", "tts_indices": [0]},
                        {"display_index": 1, "display_token": "—", "tts_indices": []},
                        {"display_index": 2, "display_token": "دوم", "tts_indices": [1]},
                        {"display_index": 3, "display_token": "سوم", "tts_indices": [2]},
                    ],
                )

        tl = runner._align_all_blocks(
            "proj_m3_cw",
            spec,
            [{"block_index": 0, "beat_ids": ["b1", "b2"], "audio_path": None}],
            _DeletedEntryAligner(),
        )
        assert [w.beat_id for w in tl.words] == ["b1", "b1", "b2"]
        assert [w.speaker_id for w in tl.words] == ["host", "host", "guest"]
    finally:
        await container.aclose()


# ---------------------------------------------------------------------------
# 7. PR #40 CodeRabbit Domain 9 & Cross-Cutting Regression Guards
# ---------------------------------------------------------------------------


@requires_ffmpeg
def test_pr40_cr_tail_pad_passes_gate4_while_mid_clip_and_all_silent_fail(
    tmp_path: Path,
) -> None:
    """Inline #1: Intentional narration tail-pad passes Gate 4; real dead air still fails."""
    from persiancraft.pipeline import runner as runner_mod
    from persiancraft.providers.audio.master import FfmpegTwoPassAudioMaster

    assert FFMPEG is not None
    # 1. Create a real 2.0s audible narration WAV, master with min_duration_s=4.0 (no BGM)
    narration_wav = tmp_path / "narr_2s.wav"
    subprocess.run(  # noqa: S603
        [
            FFMPEG, "-v", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2.0",
            "-af", "volume=-12dB",
            "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "1",
            str(narration_wav),
        ],
        check=True,
        timeout=30,
    )
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="proj_tail_pad", title="آزمون سکوت انتهایی"),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="سلام دنیا",
                tts_text="سلام دنیا",
                target_duration_ms=4000,
            )
        ],
    )
    master_meta: dict[str, Any] = {}
    master_m4a = tmp_path / "render" / "master.m4a"
    out_audio, copy_ok = runner_mod._master_live_audio_for_render(
        spec,
        [{"audio_path": str(narration_wav)}],
        FfmpegTwoPassAudioMaster(),
        [],
        tmp_path / "render",
        master_m4a,
        min_duration_s=4.0,
        master_meta=master_meta,
    )
    assert out_audio == master_m4a
    assert copy_ok is True
    assert "allowed_tail_silence_from_s" in master_meta
    assert master_meta["allowed_tail_silence_from_s"] == pytest.approx(2.0, abs=0.1)

    # Mux padded 4.0s master into a 4.0s broadcast H.264/bt709 MP4
    padded_mp4 = tmp_path / "padded_4s.mp4"
    subprocess.run(  # noqa: S603
        [
            FFMPEG, "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=s=320x568:r=30:d=4.0",
            "-i", str(master_m4a),
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
            "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-color_range", "tv",
            "-c:a", "copy", "-shortest",
            str(padded_mp4),
        ],
        check=True,
        timeout=60,
    )
    # With shared tail-padding contract -> Gate 4 PASSES!
    rec_pass = run_media_qa(
        padded_mp4,
        MediaExpectations(
            width=320,
            height=568,
            fps=30.0,
            duration_s=4.0,
            target_lufs=-14.0,
            allowed_tail_silence_from_s=master_meta["allowed_tail_silence_from_s"],
        ),
    )
    assert rec_pass["verdict"] == "PASS", rec_pass["checks"]

    # 2. Mid-clip dead air (0.5s tone + 1.5s silence + 0.5s tone, padded to 4.0s) STILL FAILS!
    mid_gap_mp4 = tmp_path / "mid_gap_4s.mp4"
    subprocess.run(  # noqa: S603
        [
            FFMPEG, "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=s=320x568:r=30:d=4.0",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:d=0.5",
            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono:d=1.5",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:d=0.5",
            "-filter_complex",
            "[0:v]scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
            "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709[v];"
            "[1:a][2:a][3:a]concat=n=3:v=0:a=1,apad=whole_dur=4.0,volume=-12dB[a]",
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-color_range", "tv",
            "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "96k", "-shortest",
            str(mid_gap_mp4),
        ],
        check=True,
        timeout=60,
    )
    rec_mid = run_media_qa(
        mid_gap_mp4,
        MediaExpectations(
            width=320,
            height=568,
            fps=30.0,
            duration_s=4.0,
            target_lufs=None,
            allowed_tail_silence_from_s=2.5,
        ),
    )
    assert rec_mid["verdict"] == "FAIL"
    assert "silence_longest_s" in rec_mid["failed_ids"]

    # 3. 100%-silent clip padded to 4.0s STILL FAILS even with allowed_tail_silence_from_s=0.5!
    all_silent_mp4 = _make_broadcast_video(
        tmp_path / "all_silent_4s.mp4",
        seconds=4.0,
        audio_expr="anullsrc=r=48000:cl=stereo",
        audio_filter="anull",
    )
    rec_silent = run_media_qa(
        all_silent_mp4,
        MediaExpectations(
            width=320,
            height=568,
            fps=30.0,
            duration_s=4.0,
            target_lufs=None,
            allowed_tail_silence_from_s=0.5,
        ),
    )
    assert rec_silent["verdict"] == "FAIL"
    assert "silence_longest_s" in rec_silent["failed_ids"]


def test_pr40_cr_media_qa_silence_precision_av_start_skew_nonascii_and_nul(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Additional media_qa findings: silence precision, A/V start skew, non-ASCII digest, NUL."""
    dummy = tmp_path / "clip.mp4"
    dummy.write_bytes(b"mp4-content")

    # 1. silencedetect preserves sub-centisecond min_duration_s (0.504, NOT 0.50)
    seen_cmds: list[list[str]] = []

    def _capture_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(media_qa, "_run", _capture_run)
    media_qa.measure_audio_silence(dummy, "ffmpeg", min_duration_s=0.504)
    assert seen_cmds and "silencedetect=n=-50dB:d=0.504" in seen_cmds[0]

    # 2. A/V start-time skew caught: video 0..2.25 vs audio 0.50..2.50 -> av_delta=0.50 -> FAIL
    monkeypatch.setattr(media_qa.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        media_qa,
        "measure_video",
        lambda *_a, **_kw: {"black_longest_s": 0.0, "black_ratio": 0.0, "freeze_longest_s": 0.0},
    )
    monkeypatch.setattr(
        media_qa,
        "measure_audio_silence",
        lambda *_a, **_kw: {"silence_longest_s": 0.0, "silence_count": 0},
    )
    skewed_probe: dict[str, Any] = {
        "width": 1080,
        "height": 1920,
        "fps": 30.0,
        "duration_s": 2.25,
        "video_duration_s": 2.25,
        "video_start_s": 0.0,
        "vcodec": "h264",
        "pix_fmt": "yuv420p",
        "color_space": "bt709",
        "color_primaries": "bt709",
        "color_transfer": "bt709",
        "has_audio": True,
        "acodec": "aac",
        "sample_rate": 48000,
        "channels": 2,
        "audio_duration_s": 2.0,
        "audio_start_s": 0.50,
    }
    monkeypatch.setattr(media_qa, "probe_media", lambda *_a, **_kw: dict(skewed_probe))
    rec_skew = run_media_qa(dummy, MediaExpectations(1080, 1920, 30.0, 2.25, target_lufs=None))
    assert "av_duration_delta_s" in rec_skew["failed_ids"]
    av_check = next(c for c in rec_skew["checks"] if c["id"] == "av_duration_delta_s")
    assert av_check["value"] == 0.5

    # 3. Non-ASCII receipt_sha256 & artifact.sha256 return structured mismatch (no TypeError)
    base_payload: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "created_utc": datetime.now(UTC).isoformat(),
        "verdict": "PASS",
        "artifact": {
            "path": str(dummy.resolve()),
            "bytes": dummy.stat().st_size,
            "sha256": media_qa.sha256_file(dummy),
        },
        "checks": [],
    }
    bad_rsha = {**base_payload, "receipt_sha256": "سلام" * 16}
    bad_rsha_path = write_receipt(bad_rsha, tmp_path / "nonascii_rsha.json")
    ok_rs, probs_rs = verify_receipt(bad_rsha_path)
    assert ok_rs is False
    assert any("receipt_sha256 mismatch" in p for p in probs_rs)

    bad_asha = {
        **base_payload,
        "artifact": {**base_payload["artifact"], "sha256": "سلام" * 16},
    }
    bad_asha["receipt_sha256"] = _canonical_sha256(bad_asha)
    bad_asha_path = write_receipt(bad_asha, tmp_path / "nonascii_asha.json")
    ok_as, probs_as = verify_receipt(bad_asha_path)
    assert ok_as is False
    assert any("artifact sha256 mismatch" in p for p in probs_as)

    # 4. Embedded NUL in artifact.path returns structured rejection (no ValueError)
    nul_payload = {
        **base_payload,
        "artifact": {**base_payload["artifact"], "path": f"{tmp_path}/bad\x00clip.mp4"},
    }
    nul_payload["receipt_sha256"] = _canonical_sha256(nul_payload)
    nul_path = write_receipt(nul_payload, tmp_path / "nul_art.json")
    ok_nul, probs_nul = verify_receipt(nul_path)
    assert ok_nul is False
    assert any("NUL" in p for p in probs_nul)

    # Ordinary missing path still returns "artifact missing"
    miss_payload = {
        **base_payload,
        "artifact": {**base_payload["artifact"], "path": str(tmp_path / "missing.mp4")},
    }
    miss_payload["receipt_sha256"] = _canonical_sha256(miss_payload)
    miss_path = write_receipt(miss_payload, tmp_path / "miss_art.json")
    ok_miss, probs_miss = verify_receipt(miss_path)
    assert ok_miss is False
    assert "artifact missing" in probs_miss


@pytest.mark.asyncio
async def test_pr40_cr_runner_post_response_unknown_hook_sfx_fallback_and_rerun_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inline #2 + unused hook SFX + fallback ZWNJ beat ownership + rerun finalize=FAILED."""
    from persiancraft.pipeline import runner as runner_mod
    from persiancraft.pipeline.runner import PolicyViolationError
    from persiancraft.providers.aligner.adapters import ElevenLabsNativeAligner
    from persiancraft.providers.voice.elevenlabs_rest import ElevenLabsPostResponseError

    assert "ElevenLabsPostResponseError" in runner_mod._AMBIGUOUS_TTS_ERROR_CLASSES

    container = build_container(_make_settings(tmp_path))
    try:
        runner = ModularPipelineRunner(container)

        # 1. Inline #2: ElevenLabsPostResponseError -> UNKNOWN_OUTCOME; HTTP 422 -> RELEASED
        spec_200 = ProjectSpecV1(
            project_meta=ProjectMeta(id="proj_el_post_resp", title="تست پاسخ ناقص"),
            beats=[
                BeatSpec(id="b0", index=0, is_hook=True, display_text="تست اول", tts_text="تست اول")
            ],
        )
        _seed_project(container, spec_200)
        spent_before = container.ledger.daily_spent_or_reserved()

        def _synth_missing_b64(_block: AudioBlockSpec) -> dict[str, Any]:
            raise ElevenLabsPostResponseError("missing 'audio_base64' on HTTP 200")

        with pytest.raises(PipelineExecutionError):
            await runner.run(
                "proj_el_post_resp",
                PipelineRunOptions(dry_run=False, expected_max_credits=500),
                synthesizer=_synth_missing_b64,
            )
        with container.db.read_connection() as conn:
            rows_200 = conn.execute(
                "SELECT status, est_credits FROM credit_ledger WHERE project_id = ?",
                ("proj_el_post_resp",),
            ).fetchall()
        assert len(rows_200) == 1
        assert str(rows_200[0]["status"]) == "UNKNOWN_OUTCOME"
        assert container.ledger.daily_spent_or_reserved() == (
            spent_before + int(rows_200[0]["est_credits"])
        )

        # Post-dispatch RuntimeError ALSO marks UNKNOWN_OUTCOME (Hard Guardrail #3)
        spec_422 = ProjectSpecV1(
            project_meta=ProjectMeta(id="proj_el_post_err", title="تست خطای پس از ارسال"),
            beats=[
                BeatSpec(id="b0", index=0, is_hook=True, display_text="تست دوم", tts_text="تست دوم")
            ],
        )
        _seed_project(container, spec_422)
        spent_before_post = container.ledger.daily_spent_or_reserved()

        def _synth_plain_err(_block: AudioBlockSpec) -> dict[str, Any]:
            raise RuntimeError("plain post-dispatch failure")

        with pytest.raises(PipelineExecutionError):
            await runner.run(
                "proj_el_post_err",
                PipelineRunOptions(dry_run=False, expected_max_credits=500),
                synthesizer=_synth_plain_err,
            )
        with container.db.read_connection() as conn:
            rows_post_err = conn.execute(
                "SELECT status, est_credits FROM credit_ledger WHERE project_id = ?",
                ("proj_el_post_err",),
            ).fetchall()
        assert len(rows_post_err) == 1
        assert str(rows_post_err[0]["status"]) == "UNKNOWN_OUTCOME"
        assert container.ledger.daily_spent_or_reserved() == (
            spent_before_post + int(rows_post_err[0]["est_credits"])
        )

        # 2. Unused hook-variant missing SFX file does NOT block primary render (valid syntax)
        render_plugin: Any = container.registry.resolve(PluginKind.RENDER)
        monkeypatch.setattr(
            render_plugin, "healthcheck", lambda: {"ok": True, "live_render_ready": True}
        )
        spec_hv_sfx = ProjectSpecV1(
            project_meta=ProjectMeta(id="proj_hv_sfx", title="تست افکت هوک"),
            beats=[
                BeatSpec(id="b0", index=0, is_hook=True, display_text="اصلی", tts_text="اصلی")
            ],
            hook_variants=[
                [
                    BeatSpec(
                        id="hv0",
                        index=0,
                        is_hook=True,
                        display_text="جایگزین",
                        tts_text="جایگزین",
                        sfx_cues=[SfxCue(sfx_id="unused_hook_sfx", offset_ms=0)],
                    )
                ]
            ],
        )
        _seed_project(container, spec_hv_sfx)
        # Preflight passes for unused hook variant missing file when include_hook_ab=False
        ctx_hv = runner_mod._RunContext(
            job_id="job_hv_sfx",
            project_id="proj_hv_sfx",
            opts=PipelineRunOptions(
                dry_run=False, execute_render=True, include_hook_ab=False, expected_max_credits=500
            ),
            render_dir=tmp_path / "render_hv",
        )
        await runner._validate_audio_assets_preflight(ctx_hv, spec_hv_sfx, require_files=True)

        # Invalid syntax on hook variant is STILL rejected
        spec_hv_bad = spec_hv_sfx.model_copy(
            update={
                "hook_variants": [
                    [
                        BeatSpec(
                            id="hv0",
                            index=0,
                            is_hook=True,
                            display_text="جایگزین",
                            tts_text="جایگزین",
                            sfx_cues=[SfxCue(sfx_id="../bad_sfx", offset_ms=0)],
                        )
                    ]
                ]
            }
        )
        with pytest.raises(PipelineExecutionError) as exc_hv_bad:
            await runner._validate_audio_assets_preflight(ctx_hv, spec_hv_bad, require_files=True)
        assert exc_hv_bad.value.code == "invalid_audio_asset_id"

        # 3. Fallback aligner ZWNJ+space beat ownership: "می‌ خواند" (bA) + "کتاب" -> [bA, bA, bB]
        spec_zwnj = ProjectSpecV1(
            project_meta=ProjectMeta(id="proj_zwnj_fb", title="تست نیم‌فاصله"),
            beats=[
                BeatSpec(
                    id="bA",
                    index=0,
                    is_hook=True,
                    speaker_id="host",
                    display_text="می\u200c خواند",
                    tts_text="می\u200cخواند",
                ),
                BeatSpec(
                    id="bB",
                    index=1,
                    speaker_id="guest",
                    display_text="کتاب",
                    tts_text="کتاب",
                ),
            ],
        )
        tl_fb = runner._align_all_blocks(
            "proj_zwnj_fb",
            spec_zwnj,
            [{"block_index": 0, "beat_ids": ["bA", "bB"], "audio_path": None, "alignment": None}],
            ElevenLabsNativeAligner(),
        )
        assert [w.display_word for w in tl_fb.words] == ["می\u200c", "خواند", "کتاب"]
        assert [w.beat_id for w in tl_fb.words] == ["bA", "bA", "bB"]
        assert [w.speaker_id for w in tl_fb.words] == ["host", "host", "guest"]

        # 4. Rerun under same job_id replaces prior finalize=EXPORTED on preflight/policy fail
        bgm_dir = container.settings.resolved_assets_dir() / "audio" / "bgm"
        bgm_dir.mkdir(parents=True, exist_ok=True)
        bgm_file = bgm_dir / "bed_loop.wav"
        bgm_file.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
        spec_rerun = ProjectSpecV1(
            project_meta=ProjectMeta(id="proj_rerun_cp", title="تست بازاجرا"),
            audio_config=AudioConfigSpec(bgm_id="bed_loop", voice_id="v1"),
            beats=[
                BeatSpec(
                    id="b0",
                    index=0,
                    is_hook=True,
                    visual_mode="real_photo",
                    display_text="عکس واقعی",
                    tts_text="عکس واقعی",
                    asset_refs=["photos/p.jpg"],
                    tasl_attributions=[
                        {
                            "title": "Street",
                            "author": "Bob",
                            "source_url": "https://example.com/p",
                            "license_id": "CC0-1.0",
                        }
                    ],
                )
            ],
        )
        _seed_project(container, spec_rerun)
        # Seed a prior finalize=EXPORTED step under job_id="job_rerun_same"
        container.db.upsert_job_step(
            job_id="job_rerun_same",
            step_key="finalize",
            stage=JobStage.EXPORTED.value,
            idempotency_key="job_rerun_same:finalize",
            payload={"disclosure_persisted": True},
        )
        # Remove BGM and rerun with execute_render=True -> finalize MUST become FAILED!
        bgm_file.unlink()
        with pytest.raises(PipelineExecutionError) as exc_re_bgm:
            await runner.run(
                "proj_rerun_cp",
                PipelineRunOptions(
                    dry_run=False,
                    execute_render=True,
                    expected_max_credits=500,
                    job_id="job_rerun_same",
                ),
                synthesizer=_dummy_synth,
            )
        assert exc_re_bgm.value.code == "missing_audio_asset"
        steps_after_bgm = {
            s["step_key"]: s["stage"] for s in container.db.get_job_steps("job_rerun_same")
        }
        assert steps_after_bgm["audio_preflight"] == JobStage.FAILED.value
        assert steps_after_bgm["finalize"] == JobStage.FAILED.value

        # Restore finalize=EXPORTED, restore BGM, disable real_photo_tasl -> finalize=FAILED!
        bgm_file.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
        container.db.upsert_job_step(
            job_id="job_rerun_same",
            step_key="finalize",
            stage=JobStage.EXPORTED.value,
            idempotency_key="job_rerun_same:finalize",
            payload={"disclosure_persisted": True},
        )
        container.registry.configure("real_photo_tasl", enabled=False)
        with pytest.raises(PolicyViolationError) as exc_re_pol:
            await runner.run(
                "proj_rerun_cp",
                PipelineRunOptions(
                    dry_run=False,
                    execute_render=False,
                    expected_max_credits=500,
                    job_id="job_rerun_same",
                ),
                synthesizer=_dummy_synth,
            )
        assert exc_re_pol.value.code == "real_photo_tasl_disabled"
        steps_after_pol = {
            s["step_key"]: s["stage"] for s in container.db.get_job_steps("job_rerun_same")
        }
        assert steps_after_pol["media_ready"] == JobStage.FAILED.value
        assert steps_after_pol["finalize"] == JobStage.FAILED.value
    finally:
        await container.aclose()


def test_pr40_cr_arch2_matting_explicit_denial_and_arch3_db_video_reassignment(
    tmp_path: Path,
) -> None:
    """Arch #2: explicit caller False overrides grant; Arch #3: video reassign clears ts."""
    from persiancraft.workers.onnx_matting import MattingValidationError, StillOnnxMattingWorker

    # Arch #2: Opted-in provider still honors explicit allow_unrestricted_licenses=False!
    mat_opt_in = CommercialMattingProvider(allow_unrestricted_licenses=True)
    # Omitted -> inherits True
    assert (
        mat_opt_in.select_model(
            runtime_profile="6gb_studio",
            requested_model="bria-rmbg-2.0",
            available_ram_gib=8.0,
        )["model_id"]
        == "bria-rmbg-2.0"
    )
    # Explicit False -> DENIED!
    with pytest.raises(ValueError, match="blocked"):
        mat_opt_in.select_model(
            runtime_profile="6gb_studio",
            requested_model="bria-rmbg-2.0",
            allow_unrestricted_licenses=False,
            available_ram_gib=8.0,
        )
    # validate_asset with explicit False -> invalid
    val_denied = mat_opt_in.validate_asset(
        "photos/subject.png",
        {"model": "bria-rmbg-2.0", "runtime_profile": "6gb_studio", "available_ram_gib": 8.0},
        allow_unrestricted_licenses=False,
    )
    assert val_denied["valid"] is False
    # StillOnnxMattingWorker(allow_unrestricted_licenses=False) + opted-in provider -> DENIED!
    worker = StillOnnxMattingWorker(
        cache_dir=tmp_path / "mat_cache",
        provider=mat_opt_in,
        runtime_profile="6gb_studio",
        allow_unrestricted_licenses=False,
        available_ram_gib=8.0,
    )
    with pytest.raises(MattingValidationError, match="blocked"):
        worker._select_model_checked(requested_model="bria-rmbg-2.0")

    # Arch #3: Reassigning external_video_id without submitted_at clears stale timestamp!
    db = Database(tmp_path / "arch3_disc.sqlite3")
    try:
        db.upsert_disclosure_record(
            "proj_arch3",
            youtube_contains_synthetic_media=True,
            c2pa_applied=True,
            eu_ai_act_art50=True,
            external_video_id="vid_old",
            submitted_at="2026-08-10T10:00:00+00:00",
        )
        # Same external_video_id without submitted_at -> preserves submitted_at
        same_vid = db.mark_youtube_synthetic_media("proj_arch3", external_video_id="vid_old")
        assert same_vid["external_video_id"] == "vid_old"
        assert same_vid["submitted_at"] == "2026-08-10T10:00:00+00:00"

        # New external_video_id without submitted_at -> MUST clear stale submitted_at to None!
        reassigned = db.mark_youtube_synthetic_media("proj_arch3", external_video_id="vid_new")
        assert reassigned["external_video_id"] == "vid_new"
        assert reassigned["submitted_at"] is None

        # Setting new timestamp then omitting both -> preserves new video + new timestamp
        with_ts = db.mark_youtube_synthetic_media(
            "proj_arch3",
            external_video_id="vid_new",
            submitted_at="2026-09-01T12:00:00+00:00",
        )
        assert with_ts["submitted_at"] == "2026-09-01T12:00:00+00:00"
        omitted = db.mark_youtube_synthetic_media("proj_arch3")
        assert omitted["external_video_id"] == "vid_new"
        assert omitted["submitted_at"] == "2026-09-01T12:00:00+00:00"

        # Same invariant holds for upsert_disclosure_record!
        reassigned_up = db.upsert_disclosure_record(
            "proj_arch3",
            youtube_contains_synthetic_media=True,
            external_video_id="vid_third",
        )
        assert reassigned_up["external_video_id"] == "vid_third"
        assert reassigned_up["submitted_at"] is None
    finally:
        db.close_all()


def test_pr40_cr_eval_case17_trailing_spaces_credit_estimate() -> None:
    """Additional (evals/harness.py:916): Case 17 estimates credits on actually dispatched text."""
    from evals.harness import _eval_cancelled_error_credit_release

    ok, detail = _eval_cancelled_error_credit_release(
        {
            "project_id": "eval_case17_spaces",
            "display_text": "سلام این یک متن آزمایشی است",
            "tts_text": "سلام این یک متن آزمایشی است          ",
            "expected_max_credits": 5000,
        },
        {
            "min_reserved_before_cancel": 1,
            "cancelled_propagated": True,
            "reserved_after_cancel": 0,
            "min_unknown_outcome_after_cancel": 1,
            "released_after_cancel": 0,
        },
    )
    assert ok is True, detail


# ---------------------------------------------------------------------------
# 8. PR #40 CodeRabbit Round 2 Regression Guards
# ---------------------------------------------------------------------------


def test_pr40_cr_r2_linter_hook_variant_monotony_media_qa_precision_and_stream_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2 Minors: linter:1174 hook-variant variety, media_qa:250 precision, media_qa:343 map."""
    # 1. linter:1174 — mixed main sequence (kinetic_typo + 3x photo_kenburns, all < 12s) has NO R20
    #    warning; hook variant using photo_kenburns (< 12s) creates 4 identical scenes -> R20 WARN!
    spec_hv_mono = ProjectSpecV1(
        project_meta=ProjectMeta(
            id="hv_r20_mono",
            title="تست تنوع واریانت",
            aspect_ratio="9:16",
            format_profile="shorts",
        ),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="هوک",
                tts_text="هوک",
                target_duration_ms=2500,
                scene_type="kinetic_typo",
            ),
            BeatSpec(
                id="b1",
                index=1,
                display_text="بدنه یک",
                tts_text="بدنه یک",
                target_duration_ms=2500,
                scene_type="photo_kenburns",
            ),
            BeatSpec(
                id="b2",
                index=2,
                display_text="بدنه دو",
                tts_text="بدنه دو",
                target_duration_ms=2500,
                scene_type="photo_kenburns",
            ),
            BeatSpec(
                id="b3",
                index=3,
                display_text="بدنه سه",
                tts_text="بدنه سه",
                target_duration_ms=2500,
                scene_type="photo_kenburns",
            ),
        ],
        hook_variants=[
            [
                BeatSpec(
                    id="hv0",
                    index=0,
                    is_hook=True,
                    display_text="هوک دوم",
                    tts_text="هوک دوم",
                    target_duration_ms=2500,
                    scene_type="photo_kenburns",
                )
            ]
        ],
    )
    rep = ProjectLinter().lint(spec_hv_mono)
    r20 = [i for i in rep.issues if i.rule_id == "R20_SCENE_VARIETY_PACING"]
    assert len(r20) == 1, [i.message for i in r20]
    assert r20[0].beat_id == "hook_variant[0].hv0"
    assert "exact same scene_type 'photo_kenburns'" in r20[0].message

    # 2. media_qa:343 — measure_audio_silence and measure_loudness map first audio stream 0:a:0
    dummy = tmp_path / "multi_track.mp4"
    dummy.write_bytes(b"mp4-bytes")
    seen_cmds: list[list[str]] = []

    def _rec_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(media_qa, "_run", _rec_run)
    media_qa.measure_audio_silence(dummy, "ffmpeg")
    media_qa.measure_loudness(dummy, "ffmpeg")
    for cmd in seen_cmds:
        map_idx = cmd.index("-map")
        assert cmd[map_idx + 1] == "0:a:0"

    # 3. media_qa:250 — unrounded A/V skew rejects 0.2504s against 0.25s limit, accepts 0.25s!
    def _probe_json(audio_start: str) -> str:
        return json.dumps(
            {
                "streams": [
                    {
                        "codec_type": "video",
                        "codec_name": "h264",
                        "pix_fmt": "yuv420p",
                        "color_space": "bt709",
                        "color_primaries": "bt709",
                        "color_transfer": "bt709",
                        "width": 1080,
                        "height": 1920,
                        "avg_frame_rate": "30/1",
                        "duration": "2.000000",
                        "start_time": "0.000000",
                    },
                    {
                        "codec_type": "audio",
                        "codec_name": "aac",
                        "sample_rate": "48000",
                        "channels": 2,
                        "duration": "2.000000",
                        "start_time": audio_start,
                    },
                ],
                "format": {"duration": "2.000000"},
            }
        )

    monkeypatch.setattr(media_qa.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        media_qa,
        "measure_video",
        lambda *_a, **_kw: {"black_longest_s": 0.0, "black_ratio": 0.0, "freeze_longest_s": 0.0},
    )
    monkeypatch.setattr(
        media_qa,
        "measure_audio_silence",
        lambda *_a, **_kw: {"silence_longest_s": 0.0, "silence_count": 0},
    )
    monkeypatch.setattr(
        media_qa,
        "_run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, _probe_json("0.250400"), ""),
    )
    rec_over = run_media_qa(dummy, MediaExpectations(1080, 1920, 30.0, 2.0, target_lufs=None))
    assert "av_duration_delta_s" in rec_over["failed_ids"]

    monkeypatch.setattr(
        media_qa,
        "_run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, _probe_json("0.250000"), ""),
    )
    rec_exact = run_media_qa(dummy, MediaExpectations(1080, 1920, 30.0, 2.0, target_lufs=None))
    assert rec_exact["verdict"] == "PASS", rec_exact["checks"]


@requires_ffmpeg
def test_pr40_cr_r2_skipped_sfx_cue_excluded_from_tail_and_mixed_cue_included(
    tmp_path: Path,
) -> None:
    """R2 Major (runner:937): skipped cue at 4.5s excluded from tail; mixed cue at 2.5s included."""
    from persiancraft.pipeline import runner as runner_mod
    from persiancraft.providers.audio.master import FfmpegTwoPassAudioMaster

    assert FFMPEG is not None
    narr_wav = tmp_path / "narr_2s.wav"
    sfx_dir = tmp_path / "assets" / "audio" / "sfx"
    sfx_dir.mkdir(parents=True, exist_ok=True)
    sfx_wav = sfx_dir / "pop.wav"
    for out_p, dur in ((narr_wav, "2.0"), (sfx_wav, "0.5")):
        subprocess.run(  # noqa: S603
            [
                FFMPEG, "-v", "error", "-y",
                "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={dur}",
                "-af", "volume=-12dB",
                "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2",
                str(out_p),
            ],
            check=True,
            timeout=30,
        )

    # 1. Cue scheduled at 4500ms on a 4.0s render is skipped by mix_sfx_bus -> tail starts at ~2.0s
    spec_skip = ProjectSpecV1(
        project_meta=ProjectMeta(id="proj_skip_sfx_tail", title="تست افکت خارج از بازه"),
        audio_config=AudioConfigSpec(post_atempo=1.0),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="سلام",
                tts_text="سلام",
                target_duration_ms=4000,
                sfx_cues=[SfxCue(sfx_id="pop", offset_ms=4500)],
            )
        ],
    )
    meta_skip: dict[str, Any] = {}
    runner_mod._master_live_audio_for_render(
        spec_skip,
        [{"audio_path": str(narr_wav)}],
        FfmpegTwoPassAudioMaster(),
        [],
        tmp_path / "render_skip",
        tmp_path / "render_skip" / "master.m4a",
        min_duration_s=4.0,
        assets_root=tmp_path / "assets",
        timed_beats=[{"id": "b0", "start_ms": 0, "end_ms": 4000}],
        master_meta=meta_skip,
    )
    assert meta_skip["allowed_tail_silence_from_s"] == pytest.approx(2.0, abs=0.1)

    # 2. Cue mixed at 2500ms (dur 0.5s -> ends 3.0s) extends active_end_s to ~3.0s
    spec_mix = ProjectSpecV1(
        project_meta=ProjectMeta(id="proj_mix_sfx_tail", title="تست افکت میکس‌شده"),
        audio_config=AudioConfigSpec(post_atempo=1.0),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="سلام",
                tts_text="سلام",
                target_duration_ms=4000,
                sfx_cues=[SfxCue(sfx_id="pop", offset_ms=2500)],
            )
        ],
    )
    meta_mix: dict[str, Any] = {}
    runner_mod._master_live_audio_for_render(
        spec_mix,
        [{"audio_path": str(narr_wav)}],
        FfmpegTwoPassAudioMaster(),
        [],
        tmp_path / "render_mix",
        tmp_path / "render_mix" / "master.m4a",
        min_duration_s=4.0,
        assets_root=tmp_path / "assets",
        timed_beats=[{"id": "b0", "start_ms": 0, "end_ms": 4000}],
        master_meta=meta_mix,
    )
    assert meta_mix["allowed_tail_silence_from_s"] == pytest.approx(3.0, abs=0.1)


@pytest.mark.asyncio
async def test_pr40_cr_r2_runner_retry_clears_preflight_blank_sfx_qa_nonlist_oauth_cancel_and_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2 Minors (runner:1644, 1701, 3820) + Arch #1 (OAuth lock cancel) + Arch #3 (db ts)."""
    import time

    from persiancraft.pipeline import runner as runner_mod
    from persiancraft.providers.voice.elevenlabs_rest import ElevenLabsRestVoiceProvider

    container = build_container(_make_settings(tmp_path))
    try:
        runner = ModularPipelineRunner(container)
        render_plugin: Any = container.registry.resolve(PluginKind.RENDER)
        monkeypatch.setattr(
            render_plugin, "healthcheck", lambda: {"ok": True, "live_render_ready": True}
        )

        # 1. runner:1701 — blank sfx_id on declared SfxCue rejected as invalid_audio_asset_id
        spec_blank_sfx = ProjectSpecV1(
            project_meta=ProjectMeta(id="proj_blank_sfx", title="تست افکت خالی"),
            beats=[
                BeatSpec(
                    id="b0",
                    index=0,
                    is_hook=True,
                    display_text="سلام",
                    tts_text="سلام",
                    sfx_cues=[SfxCue(sfx_id="   ", offset_ms=0)],
                )
            ],
        )
        _seed_project(container, spec_blank_sfx)
        with pytest.raises(PipelineExecutionError) as exc_blank:
            await runner.run(
                "proj_blank_sfx",
                PipelineRunOptions(dry_run=False, expected_max_credits=500),
                synthesizer=_dummy_synth,
            )
        assert exc_blank.value.code == "invalid_audio_asset_id"
        assert container.ledger.daily_spent_or_reserved() == 0

        # 2. runner:1644 — successful retry with same job_id clears audio_preflight=FAILED
        bgm_dir = container.settings.resolved_assets_dir() / "audio" / "bgm"
        bgm_dir.mkdir(parents=True, exist_ok=True)
        bgm_file = bgm_dir / "retry_bed.wav"
        spec_retry = ProjectSpecV1(
            project_meta=ProjectMeta(id="proj_bgm_retry", title="تست تکرار موفق"),
            audio_config=AudioConfigSpec(bgm_id="retry_bed", voice_id="v1"),
            beats=[
                BeatSpec(id="b0", index=0, is_hook=True, display_text="سلام", tts_text="سلام")
            ],
        )
        _seed_project(container, spec_retry)
        with pytest.raises(PipelineExecutionError) as exc_miss:
            await runner.run(
                "proj_bgm_retry",
                PipelineRunOptions(
                    dry_run=False,
                    execute_render=True,
                    expected_max_credits=500,
                    job_id="job_bgm_retry",
                ),
                synthesizer=_dummy_synth,
            )
        assert exc_miss.value.code == "missing_audio_asset"
        steps_fail = {
            s["step_key"]: s["stage"] for s in container.db.get_job_steps("job_bgm_retry")
        }
        assert steps_fail["audio_preflight"] == JobStage.FAILED.value

        bgm_file.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
        res_ok = await runner.run(
            "proj_bgm_retry",
            PipelineRunOptions(
                dry_run=False,
                execute_render=False,
                expected_max_credits=500,
                job_id="job_bgm_retry",
            ),
            synthesizer=_dummy_synth,
        )
        assert res_ok.final_stage == JobStage.EXPORTED
        steps_ok = {
            s["step_key"]: s["stage"] for s in container.db.get_job_steps("job_bgm_retry")
        }
        assert steps_ok["audio_preflight"] == JobStage.MEDIA_READY.value

        # 3. runner:3820 — malformed receipt {"verdict": "FAIL", "failed_ids": 42} -> no TypeError
        def _fake_render(_bundle: dict[str, Any], out_mp4: Path, **_kw: Any) -> dict[str, Any]:
            out_mp4.parent.mkdir(parents=True, exist_ok=True)
            out_mp4.write_bytes(b"mp4")
            return {"output_mp4": str(out_mp4), "bytes": 3}

        monkeypatch.setattr(render_plugin, "execute_render_bundle", _fake_render)
        monkeypatch.setattr(
            runner_mod, "_master_live_audio_for_render", lambda *_a, **_kw: (None, False)
        )
        monkeypatch.setattr(
            runner_mod,
            "run_media_qa",
            lambda _p, _e, **_kw: {"verdict": "FAIL", "failed_ids": 42},
        )
        spec_bad_qa = ProjectSpecV1(
            project_meta=ProjectMeta(id="proj_qa_int_failed", title="تست رسید خراب"),
            beats=[
                BeatSpec(id="b0", index=0, is_hook=True, display_text="سلام", tts_text="سلام")
            ],
        )
        _seed_project(container, spec_bad_qa)
        with pytest.raises(PipelineExecutionError) as exc_bad_qa:
            await runner.run(
                "proj_qa_int_failed",
                PipelineRunOptions(dry_run=False, execute_render=True, expected_max_credits=500),
                synthesizer=_dummy_synth,
            )
        assert exc_bad_qa.value.code == "media_qa_failed"
        assert "FAIL" in str(exc_bad_qa.value)

        # 4. Arch #1: Cancel while waiting on ElevenLabs OAuth refresh lock -> RELEASED (0 spend)
        oauth_tok = tmp_path / "locked_oauth.json"
        oauth_tok.write_text(
            json.dumps(
                {
                    "access_token": "tok_ok",
                    "refresh_token": "rt_ok",
                    "token_endpoint": "https://api.elevenlabs.io/v1/oauth/token",
                    "expires_at": int(time.time()) + 3600,
                }
            ),
            encoding="utf-8",
        )
        voice_prov: Any = container.registry.resolve(PluginKind.VOICE)
        assert isinstance(voice_prov, ElevenLabsRestVoiceProvider)
        monkeypatch.setattr(voice_prov._settings, "elevenlabs_api_key", None)
        monkeypatch.setattr(voice_prov._settings, "elevenlabs_oauth_token_path", oauth_tok)
        lock_entered = asyncio.Event()
        real_get_lock = ElevenLabsRestVoiceProvider._get_oauth_refresh_lock
        lock = real_get_lock(oauth_tok)
        await lock.acquire()

        orig_build_auth = voice_prov._build_auth_headers

        async def _spy_build_auth(*args: Any, **kwargs: Any) -> dict[str, str]:
            lock_entered.set()
            return await orig_build_auth(*args, **kwargs)

        monkeypatch.setattr(voice_prov, "_build_auth_headers", _spy_build_auth)
        spec_oauth_cancel = ProjectSpecV1(
            project_meta=ProjectMeta(id="proj_oauth_cancel", title="تست لغو قفل احراز"),
            audio_config=AudioConfigSpec(voice_id="voice_fa_01", model_id="eleven_v4_turbo"),
            beats=[
                BeatSpec(
                    id="b0",
                    index=0,
                    is_hook=True,
                    display_text="تست قفل احراز هویت",
                    tts_text="تست قفل احراز هویت",
                )
            ],
        )
        _seed_project(container, spec_oauth_cancel)
        spent_pre_oauth = container.ledger.daily_spent_or_reserved()
        task = asyncio.create_task(
            runner.run(
                "proj_oauth_cancel",
                PipelineRunOptions(dry_run=False, expected_max_credits=500),
            )
        )
        try:
            await asyncio.wait_for(lock_entered.wait(), timeout=2.0)
            await asyncio.sleep(0.02)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            lock.release()
        with container.db.read_connection() as conn:
            oauth_rows = conn.execute(
                "SELECT status FROM credit_ledger WHERE project_id = ?",
                ("proj_oauth_cancel",),
            ).fetchall()
        assert len(oauth_rows) == 1
        assert str(oauth_rows[0]["status"]) == "RELEASED"
        assert container.ledger.daily_spent_or_reserved() == spent_pre_oauth

        # 5. Arch #3: submitted_at without external_video_id raises ValueError
        with pytest.raises(ValueError, match="external_video_id"):
            container.db.mark_youtube_synthetic_media(
                "proj_arch3_r2", submitted_at="2026-08-10T10:00:00+00:00"
            )
        with pytest.raises(ValueError, match="external_video_id"):
            container.db.upsert_disclosure_record(
                "proj_arch3_r2",
                youtube_contains_synthetic_media=True,
                submitted_at="2026-08-10T10:00:00+00:00",
            )
    finally:
        await container.aclose()
