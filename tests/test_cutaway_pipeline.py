"""TDD regression tests for spoken/display parity, R24 linter rule, aligner, and contact sheet."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config"
PROTO_VIDEO_MD = REPO_ROOT / "projects" / "cartridge_9mm_parabellum" / "VIDEO.md"
CDP_PIPE_MJS = REPO_ROOT / "renderer" / "engine" / "cdp_pipe.mjs"
_AUDIO_TAG_RE = re.compile(r"\[[^\]]+\]")


def test_video_md_spoken_display_parity() -> None:
    from persiancraft.compositor.linter import ProjectLinter
    from persiancraft.providers.director.adapters import MarkdownVideoDirector

    video_md = PROTO_VIDEO_MD.read_text(encoding="utf-8")
    assert "\u064a" not in video_md and "\u0643" not in video_md

    spec, notes = MarkdownVideoDirector().parse_video_md_with_report(
        video_md, config_dir=CONFIG_DIR
    )
    assert notes == []
    assert spec.project_meta.fps == 30
    assert len(spec.beats) == 16

    for beat in spec.beats:
        assert beat.scene_props.get("callout_title"), f"{beat.id} missing scene_props.callout_title"
        assert not re.search(r"[+=←]", beat.display_text), (
            f"{beat.id} display_text contains telegraphic shorthand: {beat.display_text!r}"
        )
        d_words = beat.display_text.split()
        t_clean = _AUDIO_TAG_RE.sub("", beat.tts_text)
        t_words = t_clean.split()
        ratio = abs(len(d_words) - len(t_words)) / max(1, len(t_words))
        assert ratio <= 0.25, (
            f"{beat.id} display/tts parity mismatch ({len(d_words)} vs {len(t_words)}, {ratio:.2f})"
        )

    full_md_joined = "\n".join(b.display_text for b in spec.beats)
    assert "35,000 PSI" in full_md_joined
    assert "90,000 RPM" in full_md_joined
    assert "<1 ms" in full_md_joined

    report = ProjectLinter().lint(spec, live_run=True)
    assert report.passed is True and report.error_count == 0
    r24_warns = [iss for iss in report.issues if iss.rule_id == "R24_DISPLAY_TTS_PARITY"]
    assert r24_warns == []

    # R24_DISPLAY_TTS_PARITY emits WARN when display/tts word counts diverge >35% on video_plate
    from persiancraft.core.domain import BeatSpec, ProjectMeta, ProjectSpecV1

    divergent = ProjectSpecV1(
        project_meta=ProjectMeta(id="r24_warn", title="آزمون"),
        beats=[
            BeatSpec(
                id="b1",
                index=0,
                is_hook=True,
                visual_mode="video_plate",
                display_text="تیتر کوتاه",
                tts_text="[excited] این یک جملهٔ خیلی طولانی‌تر است که اصلاً با تیتر کوتاه یکی نیست",
                scene_props={"video_plate_url": "plates/b1.mp4"},
            )
        ],
    )
    div_report = ProjectLinter().lint(divergent, live_run=False)
    assert any(
        iss.rule_id == "R24_DISPLAY_TTS_PARITY" and iss.severity == "WARN" and iss.beat_id == "b1"
        for iss in div_report.issues
    )

    # Punctuation-only tokens (like em-dash) must not inflate R24 word counts
    punct_only = ProjectSpecV1(
        project_meta=ProjectMeta(id="r24_punct", title="آزمون"),
        beats=[
            BeatSpec(
                id="b1",
                index=0,
                is_hook=True,
                visual_mode="video_plate",
                display_text="فشار — دقیق",
                tts_text="فشار دقیق",
                scene_props={"video_plate_url": "plates/b1.mp4"},
            )
        ],
    )
    punct_report = ProjectLinter().lint(punct_only, live_run=False)
    assert not any(iss.rule_id == "R24_DISPLAY_TTS_PARITY" for iss in punct_report.issues)


@pytest.mark.asyncio
async def test_align_all_blocks_crosswalk_and_monotonic_timestamps(tmp_path: Path) -> None:
    from persiancraft.core.container import build_container
    from persiancraft.core.domain import (
        BeatSpec,
        ProjectMeta,
        ProjectSpecV1,
        WordTimelineV1,
        WordTiming,
    )
    from persiancraft.core.security import hash_password
    from persiancraft.core.settings import Settings
    from persiancraft.pipeline.runner import ModularPipelineRunner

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
    try:
        runner = ModularPipelineRunner(container)
        spec = ProjectSpecV1(
            project_meta=ProjectMeta(id="cw_align", title="آزمون"),
            beats=[
                BeatSpec(
                    id="b1",
                    index=0,
                    is_hook=True,
                    visual_mode="video_plate",
                    speaker_id="host",
                    display_text="فشار سی‌وپنج",
                    tts_text="فشار ۳۵",
                ),
                BeatSpec(
                    id="b2",
                    index=1,
                    visual_mode="video_plate",
                    speaker_id="expert",
                    display_text="دقیق است",
                    tts_text="دقیق است",
                ),
            ],
        )

        class _CrosswalkAligner:
            manifest = type("_M", (), {"id": "cw_aligner"})()

            def align(
                self, _audio_path: Path, _display_text: str, **_kwargs: Any
            ) -> WordTimelineV1:
                # Non-monotonic overlap & out-of-order display_index crosswalk
                return WordTimelineV1(
                    source_aligner="cw_aligner",
                    total_duration_ms=800,
                    words=[
                        WordTiming(word="فشار", display_word="فشار", start_ms=0, end_ms=200),
                        WordTiming(word="سی‌وپنج", display_word="سی‌وپنج", start_ms=190, end_ms=400),
                        WordTiming(word="دقیق", display_word="دقیق", start_ms=400, end_ms=600),
                        WordTiming(word="است", display_word="است", start_ms=600, end_ms=800),
                    ],
                    token_crosswalk=[
                        {"display_index": None, "tts_indices": [0]},
                        {"display_index": 0, "tts_indices": [1]},
                        {"display_index": 1, "tts_indices": [2]},
                        {"display_index": 2, "tts_indices": [3]},
                        {"display_index": 3, "tts_indices": [4]},
                    ],
                )

        tl = runner._align_all_blocks(
            "cw_align",
            spec,
            [{"block_index": 0, "beat_ids": ["b1", "b2"], "audio_path": None}],
            _CrosswalkAligner(),
        )
        assert [w.beat_id for w in tl.words] == ["b1", "b1", "b2", "b2"]
        assert [w.speaker_id for w in tl.words] == ["host", "host", "expert", "expert"]
        for prev, nxt in zip(tl.words, tl.words[1:], strict=False):
            assert prev.start_ms < prev.end_ms
            assert nxt.start_ms >= prev.end_ms
        assert tl.words[-1].start_ms < tl.words[-1].end_ms
    finally:
        await container.aclose()


def test_contact_sheet_samples_unique_beat_midpoints() -> None:
    from persiancraft.pipeline.preview_queue import plan_contact_sheet_timestamps
    from persiancraft.providers.render.cdp_ffmpeg import compute_beat_midpoint_timestamps

    beats_16 = [
        {"id": f"b{idx + 1}", "start_ms": idx * 3000, "end_ms": (idx + 1) * 3000}
        for idx in range(16)
    ]
    stamps_16 = compute_beat_midpoint_timestamps(
        beats_16, 16, total_duration_ms=48000, fps=30
    )
    assert stamps_16 == [idx * 3000 + 1500 for idx in range(16)]
    assert len(set(stamps_16)) == 16

    beats_20 = [
        {"id": f"b{idx + 1}", "start_ms": idx * 1000, "end_ms": (idx + 1) * 1000}
        for idx in range(20)
    ]
    stamps_20 = compute_beat_midpoint_timestamps(
        beats_20, 16, total_duration_ms=20000, fps=30
    )
    assert len(stamps_20) == 16
    assert len(set(stamps_20)) == 16
    assert stamps_20[0] == 500
    assert stamps_20[-1] == 19500

    beats_4 = [
        {"id": f"b{idx + 1}", "start_ms": idx * 2000, "end_ms": (idx + 1) * 2000}
        for idx in range(4)
    ]
    stamps_4 = compute_beat_midpoint_timestamps(
        beats_4, 6, total_duration_ms=8000, fps=30
    )
    assert len(stamps_4) == 6
    assert len(set(stamps_4)) == 6
    for mid in (1000, 3000, 5000, 7000):
        assert mid in stamps_4

    # Fallback when beats is empty
    stamps_empty = compute_beat_midpoint_timestamps([], 4, total_duration_ms=4000, fps=30)
    assert len(stamps_empty) == 4 and stamps_empty[0] == 0

    # Tiny duration still pads to exact tile_count
    stamps_tiny = compute_beat_midpoint_timestamps([], 4, total_duration_ms=1, fps=30)
    assert stamps_tiny == [0, 0, 0, 0]

    # Typeless beats (omitting start_ms/end_ms) infer intervals matching normalizeBeats
    beats_inferred = [{"id": "a"}, {"id": "b", "duration_ms": 2000}]
    stamps_inferred = compute_beat_midpoint_timestamps(
        beats_inferred, 2, total_duration_ms=4000, fps=30
    )
    assert stamps_inferred == [1000, 3000]

    # preview_queue helper consistency
    pq_stamps = plan_contact_sheet_timestamps(
        {"canvas": {"total_duration_ms": 48000, "fps": 30}, "beats": beats_16},
        (4, 4),
    )
    assert pq_stamps == stamps_16

    # Node parity check with renderer/engine/cdp_pipe.mjs
    node_bin = shutil.which("node")
    if node_bin is not None:
        js = f"""
import assert from "node:assert/strict";
import {{ computeContactSheetTimestamps }} from {json.dumps(CDP_PIPE_MJS.as_uri())};
const beats16 = {json.dumps(beats_16)};
const s16 = computeContactSheetTimestamps(48000, 16, 30, beats16);
assert.deepEqual(s16, {json.dumps(stamps_16)});
const beats20 = {json.dumps(beats_20)};
const s20 = computeContactSheetTimestamps(20000, 16, 30, beats20);
assert.deepEqual(s20, {json.dumps(stamps_20)});
const legacy = computeContactSheetTimestamps(4000, 4, 30);
assert.equal(legacy.length, 4);
assert.deepEqual(computeContactSheetTimestamps(1, 4, 30, []), [0, 0, 0, 0]);
assert.deepEqual(
    computeContactSheetTimestamps(4000, 2, 30, {json.dumps(beats_inferred)}),
    {json.dumps(stamps_inferred)},
);
"""
        proc = subprocess.run(  # noqa: S603
            [node_bin, "--input-type=module", "-e", js],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr


def test_execute_preview_frames_prefers_stdout_timestamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from persiancraft.providers.render import cdp_ffmpeg

    bundle_payload = {
        "canvas": {"width": 1080, "height": 1920, "fps": 30, "total_duration_ms": 4000},
        "beats": [{"id": "b1", "start_ms": 0, "end_ms": 4000}],
    }
    out_img = tmp_path / "sheet.jpg"

    monkeypatch.setattr(cdp_ffmpeg.shutil, "which", lambda _name: "/usr/bin/node")
    monkeypatch.setattr(
        cdp_ffmpeg, "resolve_chrome_binary", lambda _bin=None: Path("/usr/bin/chromium")
    )
    fake_script = tmp_path / "cdp_pipe.mjs"
    fake_script.write_text("// stub", encoding="utf-8")
    backend = cdp_ffmpeg.Chrome158CdpFfmpegBackend()
    monkeypatch.setattr(backend, "_resolve_cdp_pipe_script", lambda: fake_script)
    monkeypatch.setattr(cdp_ffmpeg, "_build_chrome_subprocess_env", lambda _c: {})

    def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        out_img.write_bytes(b"fakejpeg")
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps({"ok": True, "timestamps_ms": [111, 222, 333, 444]}) + "\n",
            stderr="",
        )

    monkeypatch.setattr(cdp_ffmpeg, "_run_cdp_subprocess", _fake_run)
    res = backend.execute_preview_frames(
        bundle_payload,
        out_img,
        contact_sheet="2x2",
    )
    assert res["contact_sheet_timestamps_ms"] == [111, 222, 333, 444]
