"""Phase 3 C3b Stream B tests: adaptive scdet, ReelRemixer, and Rust A2 native_accel."""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import pytest

from persiancraft.compositor.linter import ProjectLinter
from persiancraft.core import themes as themes_mod
from persiancraft.core.container import build_container
from persiancraft.core.domain import PluginKind
from persiancraft.core.plugins import DirectorProvider, PluginNotFoundError
from persiancraft.core.security import SecurityViolationError
from persiancraft.core.settings import Settings
from persiancraft.core.themes import ScdetProbeResult, probe_adaptive_scdet_cuts
from persiancraft.providers import native_accel as native_mod
from persiancraft.providers.director.reel_remixer import (
    ReelRemixer,
    ReelRemixerDirector,
    RemixOptions,
    deconstruct_reference_reel,
    synthesize_remixed_project_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config"
FAKE_MP4_HEADER = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isommp41"


def _write_fake_mp4(path: Path) -> Path:
    path.write_bytes(FAKE_MP4_HEADER + b"\x00" * 64)
    return path


def _make_minimal_png(width: int, height: int) -> bytes:
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr_chunk = struct.pack(">I", len(ihdr_data)) + b"IHDR" + ihdr_data + b"\x00\x00\x00\x00"
    iend_chunk = struct.pack(">I", 0) + b"IEND" + b"\x00\x00\x00\x00"
    return b"\x89PNG\r\n\x1a\n" + ihdr_chunk + iend_chunk


def _make_minimal_jpeg(width: int, height: int) -> bytes:
    app0_body = b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    app0 = b"\xff\xe0" + struct.pack(">H", len(app0_body) + 2) + app0_body
    sof0_body = struct.pack(">BHHB", 8, height, width, 3) + b"\x01\x11\x00\x02\x11\x01\x03\x11\x01"
    sof0 = b"\xff\xc0" + struct.pack(">H", len(sof0_body) + 2) + sof0_body
    return b"\xff\xd8" + app0 + sof0 + b"\xff\xd9"


def _make_minimal_webp_vp8x(width: int, height: int) -> bytes:
    w_m1 = width - 1
    h_m1 = height - 1
    vp8x_payload = bytes(
        [
            0,
            0,
            0,
            0,
            w_m1 & 0xFF,
            (w_m1 >> 8) & 0xFF,
            (w_m1 >> 16) & 0xFF,
            h_m1 & 0xFF,
            (h_m1 >> 8) & 0xFF,
            (h_m1 >> 16) & 0xFF,
        ]
    )
    vp8x_chunk = b"VP8X" + struct.pack("<I", len(vp8x_payload)) + vp8x_payload
    riff_size = 4 + len(vp8x_chunk)
    return b"RIFF" + struct.pack("<I", riff_size) + b"WEBP" + vp8x_chunk


def _make_scrolling_gray_frames(
    num_frames: int = 20,
    width: int = 32,
    height: int = 18,
    shift_per_frame: int = 4,
) -> bytes:
    out = bytearray()
    for f_idx in range(num_frames):
        stripe_x = (4 + f_idx * shift_per_frame) % width
        row = bytearray(width)
        for dx in range(4):
            row[(stripe_x + dx) % width] = 240
        for _ in range(height):
            out.extend(row)
    return bytes(out)


def _make_burst_pcm16(
    duration_s: float = 3.0,
    sample_rate: int = 8000,
    burst_starts_s: tuple[float, ...] = (0.5, 1.5, 2.5),
) -> bytes:
    total = int(duration_s * sample_rate)
    samples: list[int] = []
    for i in range(total):
        t = i / sample_rate
        in_burst = any(b <= t < b + 0.15 for b in burst_starts_s)
        amp = 24_000 if in_burst else 120
        samples.append(int(amp * math.sin(2.0 * math.pi * 440.0 * t)))
    return struct.pack(f"<{len(samples)}h", *samples)


def _ensure_rust_binary() -> Path:
    target_dir = Path(tempfile.gettempdir()) / "pc-native-target"
    binary = target_dir / "release" / "persiancraft-native"
    main_rs = REPO_ROOT / "rust" / "persiancraft-native" / "src" / "main.rs"
    if (
        binary.is_file()
        and os.access(binary, os.X_OK)
        and binary.stat().st_mtime >= main_rs.stat().st_mtime
    ):
        return binary
    cargo_bin = shutil.which("cargo") or "/root/.cargo/bin/cargo"
    env = dict(os.environ)
    env["CARGO_TARGET_DIR"] = str(target_dir)
    manifest = REPO_ROOT / "rust" / "persiancraft-native" / "Cargo.toml"
    res = subprocess.run(  # noqa: S603
        [cargo_bin, "build", "--release", "--manifest-path", str(manifest)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert res.returncode == 0, f"cargo build failed: {res.stderr}"
    assert binary.is_file()
    return binary


def _strip_backend(payload: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in payload.items() if k != "backend"}


# ---------------------------------------------------------------------------
# 1. Adaptive scdet tests
# ---------------------------------------------------------------------------


def test_adaptive_scdet_normal_video_single_call_preserves_t14_exact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = _write_fake_mp4(tmp_path / "normal.mp4")
    seen_vf: list[str] = []

    def _fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        seen_vf.append(cmd[cmd.index("-vf") + 1])
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout="",
            stderr=(
                "Duration: 00:00:09.00\n"
                "lavfi.scd.time: 3.0\n"
                "lavfi.scd.time: 6.0\n"
            ),
        )

    monkeypatch.setattr(themes_mod.subprocess, "run", _fake_run)
    res = probe_adaptive_scdet_cuts(clip, "/usr/bin/ffmpeg")

    assert isinstance(res, ScdetProbeResult)
    assert seen_vf == ["scale=320:-2,scdet=t=14:s=1"]
    assert res.attempts == 1
    assert res.threshold_used == 14.0
    assert res.fallback_triggered is False
    assert res.cut_times_s == (3.0, 6.0)
    assert res.median_shot_ms == 3000


def test_adaptive_scdet_sparse_pan_fallback_ref6451_steps_down(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = _write_fake_mp4(tmp_path / "pan_reel_6451.mp4")
    seen_vf: list[str] = []
    twelve_cuts = "\n".join(f"lavfi.scd.time: {i * 2.3:.2f}" for i in range(1, 13))

    def _fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        vf = cmd[cmd.index("-vf") + 1]
        seen_vf.append(vf)
        if "scdet=t=14:" in vf:
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout="",
                stderr="Duration: 00:00:30.00\nlavfi.scd.time: 14.5\n",
            )
        if "scdet=t=9:" in vf:
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout="",
                stderr=f"Duration: 00:00:30.00\n{twelve_cuts}\n",
            )
        raise AssertionError(f"Unexpected threshold call: {vf}")

    monkeypatch.setattr(themes_mod.subprocess, "run", _fake_run)
    res = probe_adaptive_scdet_cuts(clip, "/usr/bin/ffmpeg")

    assert seen_vf == [
        "scale=320:-2,scdet=t=14:s=1",
        "scale=320:-2,scdet=t=9:s=1",
    ]
    assert res.fallback_triggered is True
    assert res.threshold_used == 9.0
    assert res.attempts == 2
    assert len(res.cut_times_s) == 12
    assert res.median_shot_ms == 2300


def test_adaptive_scdet_overdense_noise_steps_up_and_rejects_symlinks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = _write_fake_mp4(tmp_path / "noisy.mp4")
    sym = tmp_path / "sym_noisy.mp4"
    sym.symlink_to(clip)
    with pytest.raises(ValueError, match="Symlink"):
        probe_adaptive_scdet_cuts(sym, "/usr/bin/ffmpeg")

    seen_vf: list[str] = []
    dense_cuts = "\n".join(f"lavfi.scd.time: {0.25 * i:.2f}" for i in range(1, 37))
    clean_cuts = "\n".join(f"lavfi.scd.time: {1.0 * i:.2f}" for i in range(1, 10))

    def _fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        vf = cmd[cmd.index("-vf") + 1]
        seen_vf.append(vf)
        if "scdet=t=14:" in vf:
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout="",
                stderr=f"Duration: 00:00:10.00\n{dense_cuts}\n",
            )
        if "scdet=t=22:" in vf:
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout="",
                stderr=f"Duration: 00:00:10.00\n{clean_cuts}\n",
            )
        raise AssertionError(f"Unexpected threshold call: {vf}")

    monkeypatch.setattr(themes_mod.subprocess, "run", _fake_run)
    res = probe_adaptive_scdet_cuts(clip, "/usr/bin/ffmpeg")

    assert seen_vf == [
        "scale=320:-2,scdet=t=14:s=1",
        "scale=320:-2,scdet=t=22:s=1",
    ]
    assert res.fallback_triggered is True
    assert res.threshold_used == 22.0
    assert res.attempts == 2
    assert len(res.cut_times_s) == 9
    assert res.median_shot_ms == 1000


# ---------------------------------------------------------------------------
# 2. ReelRemixer full pipeline & linter compliance
# ---------------------------------------------------------------------------


def test_reel_remixer_full_pipeline_zero_media_copy_and_linter_clean(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ref_video = _write_fake_mp4(tmp_path / "secret_viral_ref_6451.mp4")
    pan_bytes = _make_scrolling_gray_frames(num_frames=60, shift_per_frame=4)
    pcm_bytes = _make_burst_pcm16(duration_s=30.0, burst_starts_s=(1.0, 14.5, 27.5))
    pan_cuts_t9 = "\n".join(
        f"lavfi.scd.time: {t:.2f}"
        for t in (2.4, 5.0, 7.6, 10.2, 12.8, 15.2, 17.8, 20.4, 23.0, 25.6, 28.0)
    )

    real_run = subprocess.run

    def _fake_ffmpeg_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[Any]:
        if not cmd or cmd[0] != "/usr/bin/ffmpeg":
            return real_run(cmd, **kw)
        if "-vf" in cmd and "scdet=" in cmd[cmd.index("-vf") + 1]:
            vf = cmd[cmd.index("-vf") + 1]
            if "scdet=t=14:" in vf:
                return subprocess.CompletedProcess(
                    args=cmd,
                    returncode=0,
                    stdout="",
                    stderr="Duration: 00:00:30.00\n",
                )
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout="",
                stderr=f"Duration: 00:00:30.00\n{pan_cuts_t9}\n",
            )
        if "-pix_fmt" in cmd and "gray" in cmd:
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout=pan_bytes,
                stderr=b"Stream #0:0: Video: h264, yuv420p, 1080x1920, 30 fps\n",
            )
        if "-f" in cmd and "s16le" in cmd:
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout=pcm_bytes,
                stderr=b"",
            )
        raise AssertionError(f"Unexpected FFmpeg cmd: {cmd}")

    monkeypatch.setattr(subprocess, "run", _fake_ffmpeg_run)

    remixer = ReelRemixer(ffmpeg_bin="/usr/bin/ffmpeg", config_dir=CONFIG_DIR)
    blueprint, spec = remixer.remix(
        ref_video,
        project_id="remix_finance_01",
        title="راز مدیریت سرمایه در تورم",
        topic="مدیریت سرمایه شخصی",
        audio_profile="reels_shorts_competitive",
    )

    # Blueprint assertions
    assert blueprint.schema_version == "1.0"
    assert blueprint.source_media_copied is False
    assert blueprint.source_duration_ms == 30_000
    assert blueprint.aspect_ratio == "9:16"
    assert blueprint.scdet_fallback_triggered is True
    assert blueprint.scdet_threshold_used == 9.0
    acts_present = {beat.act for beat in blueprint.beats}
    assert acts_present == {"hook", "setup", "climax", "payoff"}
    assert blueprint.beats[0].act == "hook"
    assert blueprint.beats[0].duration_ms <= 3000
    assert any(b.pan_velocity > 0.0 for b in blueprint.beats)
    assert blueprint.audio_profile.peak_rms > blueprint.audio_profile.mean_rms > 0.0
    assert len(blueprint.audio_profile.energy_peaks_ms) >= 2

    playbook = json.loads((CONFIG_DIR / "shorts_playbook.json").read_text(encoding="utf-8"))
    assert blueprint.hook_archetype_id in {h["id"] for h in playbook["hooks"]}
    assert blueprint.body_structure_id in {b["id"] for b in playbook["body_structures"]}
    assert blueprint.ending_structure_id in {e["id"] for e in playbook["endings"]}

    # Synthesized ProjectSpecV1 assertions
    assert spec.project_meta.aspect_ratio == "9:16"
    assert spec.project_meta.style_pack_id == "blueprint_puppet"
    assert spec.beats[0].is_hook is True
    assert spec.beats[0].camera_preset == "cu"
    assert spec.beats[0].scene_props["choreography_mode"] == "hook_fast"
    assert spec.beats[0].scene_props["text_fx"] == {"id": "T01"}
    assert spec.beats[0].scene_props["puppet"]["acting_macros"] == [
        {"macro": "double_take", "at": 0.2}
    ]
    assert "acting_macros" not in spec.beats[0].scene_props

    climax_beats = [b for b in spec.beats if b.scene_props.get("act") == "climax"]
    assert len(climax_beats) >= 1
    climax_props = climax_beats[0].scene_props
    assert climax_props["rig_mode"] == "stickman_3d"
    assert climax_props["stage_3d"] == "chart_arena_3d"
    assert climax_props["polytope_4d"] == {"preset": "tesseract_8cell"}
    assert climax_props["time_sculpt"] == {"mode": "bullet_time", "orbit_deg": 72}
    assert climax_props["vfx_preset"] == {"preset": "flying_bills", "count": 48}
    assert climax_props["choreography_mode"] == "staged_5"
    assert climax_props["puppet"]["acting_macros"] == [{"macro": "eureka_jump", "at": 0.15}]
    assert "acting_macros" not in climax_props

    setup_beats = [b for b in spec.beats if b.scene_props.get("act") == "setup"]
    assert len(setup_beats) >= 1
    for sb in setup_beats:
        assert sb.camera_preset in {"ms", "dolly_push", "cu"}
        assert sb.scene_props["choreography_mode"] == "staged_5"
        assert "staging_mode" not in sb.scene_props
        assert sb.scene_props["stage_formation"] in {"duo_dialogue", "ots_pair"}
        actors = sb.scene_props["actors"]
        assert actors[0]["id"] == "host"
        assert actors[0]["speaker_id"] == "host"
        assert actors[0]["pose"] == "explain_open"
        assert actors[1]["id"] == "skeptic"
        assert actors[1]["speaker_id"] == "skeptic"
        assert actors[1]["pose"] in {"shrug_confused", "thinking_chin"}
        assert sb.scene_props["puppet"]["acting_macros"]
        assert actors[0]["acting_macros"] == sb.scene_props["puppet"]["acting_macros"]

    payoff_beats = [b for b in spec.beats if b.scene_props.get("act") == "payoff"]
    assert len(payoff_beats) >= 1
    assert payoff_beats[-1].camera_preset == "ms"
    assert payoff_beats[-1].scene_props["puppet"]["acting_macros"] == [
        {"macro": "mic_drop", "at": 0.35}
    ]
    assert "acting_macros" not in payoff_beats[-1].scene_props
    assert payoff_beats[-1].scene_props["seamless_loop_ready"] is True

    assert spec.extensions["audio_master_profile"]["target_lufs"] == -14.0
    assert spec.extensions["audio_master_profile"]["true_peak_dbtp"] == -1.0
    assert spec.extensions["source_media_copied"] is False

    # Hard zero-leak invariant: zero reference paths or asset_refs
    dumped_json = spec.model_dump_json()
    assert "secret_viral_ref_6451" not in dumped_json
    assert str(ref_video) not in dumped_json
    for beat in spec.beats:
        assert beat.visual_mode == "vector_motion"
        assert beat.scene_type == "blueprint_puppet"
        assert beat.asset_refs == []
        assert beat.world_id == "remix_finance_01_world"

    # Passes ProjectLinter with 0 ERRORs
    qa_report = ProjectLinter(config_dir=CONFIG_DIR).lint(spec, config_dir=CONFIG_DIR)
    assert qa_report.error_count == 0, f"Unexpected linter errors: {qa_report.issues}"
    assert qa_report.passed is True

    # Documentary audio profile check + UTS #55 spoofing rejection
    doc_spec = synthesize_remixed_project_spec(
        blueprint,
        project_id="remix_doc_02",
        title="مستند تحلیل اقتصاد",
        topic="اقتصاد رفتاری",
        include_3d_climax=False,
        audio_profile="studio_documentary",
    )
    assert doc_spec.extensions["audio_master_profile"]["target_lufs"] == -18.0
    assert doc_spec.extensions["audio_master_profile"]["true_peak_dbtp"] == -1.5

    with pytest.raises(SecurityViolationError):
        synthesize_remixed_project_spec(
            blueprint,
            project_id="remix_spoof",
            title="عنوان عادی",
            topic="موضوع خطرناک\u202eتزریق",
        )

    # Director plugin remix_reel + prepare_handoff end-to-end
    director = ReelRemixerDirector()
    dir_bp, dir_spec = director.remix_reel(
        ref_video,
        project_id="remix_director_03",
        title="ساختار وایرال ریلز",
        topic="اقتصاد دیجیتال",
        ffmpeg_bin="/usr/bin/ffmpeg",
        config_dir=CONFIG_DIR,
    )
    assert dir_bp.source_media_copied is False
    handoff = director.prepare_handoff(dir_spec)
    assert handoff["mode"] == "reel_remixer_director"
    assert handoff["provider_id"] == "reel_remixer_director"
    assert handoff["source_media_copied"] is False
    assert handoff["beat_count"] == len(dir_spec.beats)


def test_deconstruct_rejects_symlink_and_invalid_magic(tmp_path: Path) -> None:
    real_vid = _write_fake_mp4(tmp_path / "real.mp4")
    sym_vid = tmp_path / "link.mp4"
    sym_vid.symlink_to(real_vid)
    with pytest.raises(ValueError, match="Symlink"):
        deconstruct_reference_reel(sym_vid, ffmpeg_bin="/usr/bin/ffmpeg")

    bad_vid = tmp_path / "not_video.mp4"
    bad_vid.write_bytes(b"NOT_A_REAL_VIDEO_FILE_HEADER_12345")
    with pytest.raises(ValueError, match="magic"):
        deconstruct_reference_reel(bad_vid, ffmpeg_bin="/usr/bin/ffmpeg")


def test_deconstruct_silent_no_audio_and_t6_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = _write_fake_mp4(tmp_path / "silent_pan.mp4")
    real_run = subprocess.run

    def _fake_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[Any]:
        if not cmd or cmd[0] != "/usr/bin/ffmpeg":
            return real_run(cmd, **kw)
        if "-vf" in cmd and "scdet=" in cmd[cmd.index("-vf") + 1]:
            vf = cmd[cmd.index("-vf") + 1]
            if "scdet=t=6:" in vf:
                return subprocess.CompletedProcess(
                    args=cmd,
                    returncode=0,
                    stdout="",
                    stderr=(
                        "Duration: 00:00:12.00\n"
                        "lavfi.scd.time: 2.5\n"
                        "lavfi.scd.time: 5.5\n"
                        "lavfi.scd.time: 9.0\n"
                    ),
                )
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout="",
                stderr="Duration: 00:00:12.00\n",
            )
        if "-f" in cmd and "s16le" in cmd:
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=1,
                stdout=b"",
                stderr=b"Output file does not contain any stream",
            )
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=b"",
            stderr=b"",
        )

    monkeypatch.setattr(subprocess, "run", _fake_run)
    bp = deconstruct_reference_reel(clip, ffmpeg_bin="/usr/bin/ffmpeg", config_dir=CONFIG_DIR)
    assert bp.scdet_fallback_triggered is True
    assert bp.scdet_threshold_used == 6.0
    assert bp.audio_profile.mean_rms == 0.0
    assert bp.audio_profile.silence_ratio == 1.0
    assert bp.audio_profile.energy_peaks_ms == []
    assert bp.source_media_copied is False


# ---------------------------------------------------------------------------
# 3. ReelRemixerDirector plugin registration & config parity
# ---------------------------------------------------------------------------


def test_reel_remixer_director_registration_and_opt_in_chain(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    container = build_container(settings)
    registry = container.registry

    assert len(PluginKind) == 9
    default_chain_ids = [p.manifest.id for p in registry.resolve_chain(PluginKind.DIRECTOR)]
    assert default_chain_ids == [
        "interactive_handoff",
        "manual_editor",
        "markdown_video_director",
    ]

    plugin = registry.get("reel_remixer_director")
    assert isinstance(plugin, ReelRemixerDirector)
    assert isinstance(plugin, DirectorProvider)
    assert plugin.manifest.kind == PluginKind.DIRECTOR
    assert plugin.manifest.enabled is False
    assert plugin.manifest.priority == 40
    assert plugin.healthcheck()["ok"] is True

    plugins_cfg = json.loads((CONFIG_DIR / "plugins.json").read_text(encoding="utf-8"))["plugins"]
    rr_cfg = plugins_cfg["reel_remixer_director"]
    assert rr_cfg["enabled"] is False
    assert rr_cfg["priority"] == 40
    assert rr_cfg["config"] == ReelRemixerDirector().manifest.config
    assert rr_cfg["config"] == plugin.manifest.config

    with pytest.raises(PluginNotFoundError, match="disabled"):
        registry.resolve(PluginKind.DIRECTOR, preferred_id="reel_remixer_director")

    registry.configure("reel_remixer_director", enabled=True)
    resolved = registry.resolve(PluginKind.DIRECTOR, preferred_id="reel_remixer_director")
    assert resolved.manifest.id == "reel_remixer_director"


# ---------------------------------------------------------------------------
# 4. Rust A2 persiancraft-native + pure-Python fallback parity
# ---------------------------------------------------------------------------


def test_native_accel_rust_and_python_exact_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binary = _ensure_rust_binary()
    monkeypatch.setenv("PERSIANCRAFT_NATIVE_BIN", str(binary))
    assert native_mod.resolve_native_binary() == binary

    # 1. plate-guard parity across PNG, JPEG, WebP, oversized 5000x5000 PNG, symlink, bad magic
    valid_png = tmp_path / "plate_ok.png"
    valid_png.write_bytes(_make_minimal_png(1080, 1920))

    valid_jpg = tmp_path / "plate_ok.jpg"
    valid_jpg.write_bytes(_make_minimal_jpeg(1920, 1080))

    valid_webp = tmp_path / "plate_ok.webp"
    valid_webp.write_bytes(_make_minimal_webp_vp8x(1080, 1920))

    huge_png = tmp_path / "plate_huge.png"
    huge_png.write_bytes(_make_minimal_png(5000, 5000))

    sym_png = tmp_path / "plate_sym.png"
    sym_png.symlink_to(valid_png)

    bad_file = tmp_path / "plate_bad.bin"
    bad_file.write_bytes(b"PLAIN_TEXT_NOT_IMAGE")

    for target, expect_ok, expect_reason in (
        (valid_png, True, None),
        (valid_jpg, True, None),
        (valid_webp, True, None),
        (huge_png, False, "dimensions_exceed_limit"),
        (sym_png, False, "symlink_rejected"),
        (bad_file, False, "unsupported_magic"),
    ):
        rust_res = native_mod.plate_guard(target, use_native=True)
        py_res = native_mod.plate_guard(target, use_native=False)
        assert rust_res["backend"] == "rust"
        assert py_res["backend"] == "python"
        assert rust_res["ok"] is expect_ok
        assert rust_res["reason"] == expect_reason
        assert _strip_backend(rust_res) == _strip_backend(py_res)

    assert native_mod.plate_guard(huge_png, use_native=True)["pixels"] == 25_000_000

    # 2. zwnj-audit parity (valid Persian ZWNJ vs consecutive ZWNJ + UTS #55 spoofing)
    clean_fa = "برنامه\u200cریزی دقیق می\u200cسازیم"
    rust_clean = native_mod.zwnj_audit(clean_fa, use_native=True)
    py_clean = native_mod.zwnj_audit(clean_fa, use_native=False)
    assert rust_clean["backend"] == "rust"
    assert py_clean["backend"] == "python"
    assert rust_clean["ok"] is True
    assert rust_clean["zwnj_count"] == 2
    assert _strip_backend(rust_clean) == _strip_backend(py_clean)

    spoofed_fa = "می\u200c\u200cروم\u202e\u2028\u2066"
    rust_bad = native_mod.zwnj_audit(spoofed_fa, use_native=True)
    py_bad = native_mod.zwnj_audit(spoofed_fa, use_native=False)
    assert rust_bad["backend"] == "rust"
    assert py_bad["backend"] == "python"
    assert rust_bad["ok"] is False
    assert rust_bad["broken_zwnj_runs"] == 1
    assert rust_bad["spoofing_chars"] == 3
    assert _strip_backend(rust_bad) == _strip_backend(py_bad)

    # 3. rms-envelope parity on synthetic PCM16 bursts and empty input
    pcm = _make_burst_pcm16(duration_s=3.0, burst_starts_s=(0.5, 1.5, 2.5))
    rust_rms = native_mod.compute_rms_envelope(
        pcm, sample_rate=8000, window_ms=100, use_native=True
    )
    py_rms = native_mod.compute_rms_envelope(
        pcm, sample_rate=8000, window_ms=100, use_native=False
    )
    assert rust_rms["backend"] == "rust"
    assert py_rms["backend"] == "python"
    assert rust_rms["energy_peaks_ms"] == [500, 1500, 2500]
    assert _strip_backend(rust_rms) == _strip_backend(py_rms)

    rust_empty = native_mod.compute_rms_envelope(
        b"", sample_rate=8000, window_ms=100, use_native=True
    )
    py_empty = native_mod.compute_rms_envelope(
        b"", sample_rate=8000, window_ms=100, use_native=False
    )
    assert rust_empty["backend"] == "rust"
    assert py_empty["backend"] == "python"
    assert rust_empty["silence_ratio"] == 1.0
    assert _strip_backend(rust_empty) == _strip_backend(py_empty)


def test_reel_remixer_dense_36_cut_coalesces_and_passes_project_linter() -> None:
    """Dense 36-cut 50s reels (Ref 6451 profile) coalesce cleanly under R12/R17/R07 caps."""
    from persiancraft.providers.director.reel_remixer import (
        AudioEnergyProfile,
        ReelCutBeat,
        SemanticBlueprintV1,
        synthesize_remixed_project_spec,
    )

    dense_beats = [
        ReelCutBeat(
            index=i,
            start_ms=i * 1400,
            end_ms=(i + 1) * 1400,
            duration_ms=1400,
            act="hook" if i == 0 else "climax" if i == 18 else "payoff" if i >= 32 else "setup",
            pan_velocity=0.22,
            audio_energy=0.18,
            pattern_interrupt=(i % 2 == 0),
        )
        for i in range(36)
    ]
    bp = SemanticBlueprintV1(
        source_duration_ms=50_400,
        aspect_ratio="9:16",
        scdet_threshold_used=9.0,
        scdet_fallback_triggered=True,
        median_shot_ms=1400,
        hook_archetype_id="H05",
        body_structure_id="B08",
        ending_structure_id="E01",
        audio_profile=AudioEnergyProfile(
            mean_rms=0.13,
            peak_rms=0.41,
            silence_ratio=0.02,
            energy_peaks_ms=[500, 14_000, 32_000],
            window_ms=100,
        ),
        beats=dense_beats,
    )
    spec = synthesize_remixed_project_spec(
        bp,
        project_id="remix_dense_36_demo",
        title="بازسازی ریلز پنجاه‌ثانیه‌ای",
        topic="چرا زبان فارسی هم ساده است هم شگفت‌انگیز؟",
    )
    report = ProjectLinter().lint(spec)
    assert report.passed is True
    assert spec.project_meta.fps == 30
    assert len(spec.beats) <= 16
    assert any(len(b.scene_props.get("sub_cuts_ms", [])) > 1 for b in spec.beats)
    blocked_rules = {
        "R07_LINE_LENGTH_OVERFLOW",
        "R12_CHAR_BUDGET_CAP",
        "R17_CAPTION_READING_SPEED",
    }
    assert not any(i.rule_id in blocked_rules for i in report.issues)


# ---------------------------------------------------------------------------
# 5. PR #66 Hardening TDD Tests (P0/P1/P2 + RemixOptions + Rust/Py Parity)
# ---------------------------------------------------------------------------


def test_reel_remixer_600s_video_clamped_to_180s_and_coalesced_under_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """600s reference videos clamp to 180s, keep climax/payoff inside analyzed zone, <=14 beats."""
    clip = _write_fake_mp4(tmp_path / "long_600s_viral.mp4")
    # 58 cuts every 3s across 0..177s plus Duration: 00:10:00.00 (600s)
    cuts_stderr = "\n".join(f"lavfi.scd.time: {i * 3.0:.2f}" for i in range(1, 59))
    seen_pan_cmd: list[str] = []
    seen_audio_cmd: list[str] = []
    real_run = subprocess.run

    def _fake_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[Any]:
        if not cmd or cmd[0] != "/usr/bin/ffmpeg":
            return real_run(cmd, **kw)
        if "-vf" in cmd and "scdet=" in cmd[cmd.index("-vf") + 1]:
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout=b"",
                stderr=f"Duration: 00:10:00.00\n{cuts_stderr}\n".encode(),
            )
        if "-pix_fmt" in cmd and "gray" in cmd:
            seen_pan_cmd.extend(cmd)
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout=_make_scrolling_gray_frames(num_frames=40, shift_per_frame=3),
                stderr=b"Stream #0:0: Video: h264, yuv420p, 1080x1920, 30 fps\n",
            )
        if "-f" in cmd and "s16le" in cmd:
            seen_audio_cmd.extend(cmd)
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout=_make_burst_pcm16(duration_s=5.0, burst_starts_s=(1.0, 3.0)),
                stderr=b"",
            )
        raise AssertionError(f"Unexpected FFmpeg cmd: {cmd}")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    # Verify corrupt-PTS output caps on pan & audio probes
    opts = RemixOptions(
        project_id="remix_600s_hardened",
        title="تحلیل ریلز بلند ده‌دقیقه‌ای",
        topic="اقتصاد دیجیتال",
        adaptive_scdet_min=4.5,
        adaptive_scdet_max=35.0,
    )
    remixer = ReelRemixer(ffmpeg_bin="/usr/bin/ffmpeg", config_dir=CONFIG_DIR)
    bp, spec = remixer.remix(clip, options=opts)

    # Pan probe output cap (-frames:v 360 after -i)
    assert "-frames:v" in seen_pan_cmd
    pan_i_idx = seen_pan_cmd.index("-i")
    pan_fv_idx = seen_pan_cmd.index("-frames:v")
    assert pan_fv_idx > pan_i_idx
    assert seen_pan_cmd[pan_fv_idx + 1] == "360"

    # Audio probe output cap (-t 180 after -i)
    audio_i_idx = seen_audio_cmd.index("-i")
    output_t_indices = [
        i for i, tok in enumerate(seen_audio_cmd) if tok == "-t" and i > audio_i_idx
    ]
    assert output_t_indices, f"Expected output-side -t cap in audio cmd: {seen_audio_cmd}"
    assert seen_audio_cmd[output_t_indices[0] + 1] == "180"

    # Blueprint clamped strictly to 180_000ms
    assert bp.source_duration_ms == 180_000
    assert all(b.end_ms <= 180_000 for b in bp.beats)
    climax_bp = [b for b in bp.beats if b.act == "climax"]
    payoff_bp = [b for b in bp.beats if b.act == "payoff"]
    assert climax_bp and all(b.end_ms <= 180_000 for b in climax_bp)
    assert payoff_bp and all(b.end_ms <= 180_000 for b in payoff_bp)

    # Coalesced strictly to <= 14 beats and passes ProjectLinter
    assert len(spec.beats) <= 14
    assert {b.scene_props["act"] for b in spec.beats} == {"hook", "setup", "climax", "payoff"}
    assert spec.project_meta.style_pack_id == "blueprint_puppet"
    qa_report = ProjectLinter(config_dir=CONFIG_DIR).lint(spec, config_dir=CONFIG_DIR)
    assert qa_report.passed is True, f"Linter issues: {qa_report.issues}"
    assert qa_report.error_count == 0


def test_remix_options_wires_custom_adaptive_scdet_thresholds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RemixOptions wires adaptive_scdet_min/max directly into probe_adaptive_scdet_cuts."""
    clip = _write_fake_mp4(tmp_path / "custom_scdet.mp4")
    seen_vf: list[str] = []
    real_run = subprocess.run

    def _fake_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[Any]:
        if not cmd or cmd[0] != "/usr/bin/ffmpeg":
            return real_run(cmd, **kw)
        if "-vf" in cmd and "scdet=" in cmd[cmd.index("-vf") + 1]:
            vf = cmd[cmd.index("-vf") + 1]
            seen_vf.append(vf)
            if "scdet=t=4.5:" in vf:
                return subprocess.CompletedProcess(
                    args=cmd,
                    returncode=0,
                    stdout=b"",
                    stderr=b"Duration: 00:00:15.00\nlavfi.scd.time: 3.0\nlavfi.scd.time: 7.0\n",
                )
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout=b"",
                stderr=b"Duration: 00:00:15.00\n",
            )
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    opts = RemixOptions(
        project_id="remix_opts_wire",
        title="عنوان تست",
        topic="مدیریت زمان",
        adaptive_scdet_min=4.5,
        adaptive_scdet_max=36.0,
    )
    bp, spec = ReelRemixer(ffmpeg_bin="/usr/bin/ffmpeg", config_dir=CONFIG_DIR).remix(
        clip, options=opts
    )
    assert seen_vf == [
        "scale=320:-2,scdet=t=14:s=1",
        "scale=320:-2,scdet=t=9:s=1",
        "scale=320:-2,scdet=t=6:s=1",
        "scale=320:-2,scdet=t=4.5:s=1",
    ]
    assert bp.scdet_threshold_used == 4.5
    assert spec.project_meta.id == "remix_opts_wire"
    assert spec.project_meta.style_pack_id == "blueprint_puppet"

    # Invalid scdet bounds rejected by RemixOptions
    with pytest.raises(ValueError, match="adaptive_scdet_min"):
        RemixOptions(
            project_id="bad_bounds",
            title="عنوان",
            topic="موضوع",
            adaptive_scdet_min=25.0,
            adaptive_scdet_max=10.0,
        )

    # Direct 600s / 200-beat synthetic blueprint coalesces strictly to <= 14 beats and passes linter
    from persiancraft.providers.director.reel_remixer import (
        AudioEnergyProfile,
        ReelCutBeat,
        SemanticBlueprintV1,
    )

    synthetic_200 = [
        ReelCutBeat(
            index=i,
            start_ms=i * 3000,
            end_ms=(i + 1) * 3000,
            duration_ms=3000,
            act="hook" if i == 0 else "climax" if i == 100 else "payoff" if i >= 185 else "setup",
            pan_velocity=0.18,
            audio_energy=0.22,
            pattern_interrupt=(i % 3 == 0),
        )
        for i in range(200)
    ]
    bp_600 = SemanticBlueprintV1(
        source_duration_ms=600_000,
        aspect_ratio="9:16",
        scdet_threshold_used=14.0,
        scdet_fallback_triggered=False,
        median_shot_ms=3000,
        hook_archetype_id="H05",
        body_structure_id="B08",
        ending_structure_id="E01",
        audio_profile=AudioEnergyProfile(mean_rms=0.2, peak_rms=0.5, silence_ratio=0.1),
        beats=synthetic_200,
    )
    spec_600 = synthesize_remixed_project_spec(
        bp_600,
        options=RemixOptions(
            project_id="remix_synthetic_600s",
            title="تحلیل ساختار ویدیوی بلند",
            topic="مدیریت سرمایه شخصی",
        ),
    )
    assert len(spec_600.beats) <= 14
    assert {b.scene_props["act"] for b in spec_600.beats} == {"hook", "setup", "climax", "payoff"}
    report_600 = ProjectLinter(config_dir=CONFIG_DIR).lint(spec_600, config_dir=CONFIG_DIR)
    assert report_600.passed is True, f"Linter issues on 600s spec: {report_600.issues}"
    assert report_600.error_count == 0


def test_themes_scdet_rejects_bad_thresholds_fifos_and_handles_non_utf8_stderr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """themes.py rejects NaN/Inf/<=0/>100 thresholds, FIFOs/dirs, and decodes non-UTF8 bytes."""
    for bad in (float("nan"), float("inf"), float("-inf"), 0.0, -3.5, 100.1, True):
        with pytest.raises(ValueError):
            themes_mod._format_scdet_threshold(bad)

    assert themes_mod._format_scdet_threshold(14.0) == "14"
    assert themes_mod._format_scdet_threshold(4.5) == "4.5"

    # Reject directory & FIFO without blocking
    with pytest.raises(ValueError, match="regular file"):
        probe_adaptive_scdet_cuts(tmp_path, "/usr/bin/ffmpeg")

    fifo_path = tmp_path / "trap.mp4"
    os.mkfifo(fifo_path)
    with pytest.raises(ValueError, match="regular file"):
        probe_adaptive_scdet_cuts(fifo_path, "/usr/bin/ffmpeg")
    with pytest.raises(ValueError, match="regular file"):
        deconstruct_reference_reel(fifo_path, ffmpeg_bin="/usr/bin/ffmpeg")

    # Non-UTF8 raw bytes stderr decoded with errors="replace" (text=False)
    clip = _write_fake_mp4(tmp_path / "latin1_meta.mp4")
    seen_text_kw: list[object] = []

    def _fake_bytes_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[bytes]:
        seen_text_kw.append(kw.get("text"))
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=b"",
            stderr=(
                b"Input #0: title=\xff\xfe\x80invalid_utf8\n"
                b"Duration: 00:00:09.00\n"
                b"lavfi.scd.time: 3.0\n"
                b"lavfi.scd.time: 6.0\n"
            ),
        )

    monkeypatch.setattr(themes_mod.subprocess, "run", _fake_bytes_run)
    res = probe_adaptive_scdet_cuts(clip, "/usr/bin/ffmpeg")
    assert seen_text_kw == [None] or seen_text_kw == [False]
    assert res.cut_times_s == (3.0, 6.0)
    assert res.median_shot_ms == 3000


def test_native_accel_hardening_non_utf8_paths_limits_floats_surrogates_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rust binary & Python fallback have exact parity on non-UTF8 paths, caps, floats & errors."""
    binary = _ensure_rust_binary()
    monkeypatch.setenv("PERSIANCRAFT_NATIVE_BIN", str(binary))

    # 1. Non-UTF8 OS path: zero panic on both missing & existing valid PNG
    raw_dir = os.fsencode(tmp_path)
    missing_non_utf8 = os.fsdecode(raw_dir + b"/missing_\xff\xfe.png")
    proc_missing = subprocess.run(  # noqa: S603
        [os.fsencode(binary), b"plate-guard", os.fsencode(missing_non_utf8)],
        capture_output=True,
        check=False,
        timeout=10,
    )
    assert proc_missing.returncode == 0, f"Unexpected panic/exit: {proc_missing.stderr!r}"
    parsed_missing = json.loads(proc_missing.stdout.decode("utf-8"))
    assert parsed_missing["ok"] is False
    assert parsed_missing["reason"] == "file_not_found"

    valid_non_utf8_bytes = raw_dir + b"/plate_\xff_ok.png"
    with open(valid_non_utf8_bytes, "wb") as fh:
        fh.write(_make_minimal_png(640, 480))
    valid_non_utf8 = os.fsdecode(valid_non_utf8_bytes)
    rust_non_utf8 = native_mod.plate_guard(valid_non_utf8, use_native=True)
    py_non_utf8 = native_mod.plate_guard(valid_non_utf8, use_native=False)
    assert rust_non_utf8["backend"] == "rust"
    assert rust_non_utf8["ok"] is True
    assert _strip_backend(rust_non_utf8) == _strip_backend(py_non_utf8)

    # 2. FIFO, directory, and ENOTDIR read_error parity
    fifo_plate = tmp_path / "fifo_plate.png"
    os.mkfifo(fifo_plate)
    regular_png = tmp_path / "regular_parent.png"
    regular_png.write_bytes(_make_minimal_png(320, 240))
    enotdir_path = regular_png / "child.png"

    for target, expected_reason in (
        (fifo_plate, "not_a_regular_file"),
        (tmp_path, "not_a_regular_file"),
        (enotdir_path, "read_error"),
    ):
        r_res = native_mod.plate_guard(target, use_native=True)
        p_res = native_mod.plate_guard(target, use_native=False)
        assert r_res["backend"] == "rust"
        assert p_res["backend"] == "python"
        assert r_res["ok"] is False
        assert r_res["reason"] == expected_reason
        assert _strip_backend(r_res) == _strip_backend(p_res)

    # 3. Oversize zwnj-audit (> 4 MiB) rejected cleanly by Rust binary (exit 1) & Python
    oversize_text = b"a" * (native_mod.MAX_ZWNJ_BYTES + 16)
    proc_zwnj = subprocess.run(  # noqa: S603
        [str(binary), "zwnj-audit"],
        input=oversize_text,
        capture_output=True,
        check=False,
        timeout=15,
    )
    assert proc_zwnj.returncode == 1
    zwnj_err = json.loads(proc_zwnj.stdout.decode("utf-8"))
    assert zwnj_err["ok"] is False
    assert zwnj_err["error"] == "input_too_large"
    with pytest.raises(ValueError, match="input_too_large"):
        native_mod.zwnj_audit("a" * (native_mod.MAX_ZWNJ_BYTES + 16), use_native=False)

    # 4. Oversize rms-envelope (> 64 MiB) rejected cleanly by Rust binary (exit 1) & Python
    oversize_pcm = b"\x00" * (native_mod.MAX_PCM_BYTES + 4)
    proc_rms = subprocess.run(  # noqa: S603
        [str(binary), "rms-envelope", "8000", "100"],
        input=oversize_pcm,
        capture_output=True,
        check=False,
        timeout=20,
    )
    assert proc_rms.returncode == 1
    rms_err = json.loads(proc_rms.stdout.decode("utf-8"))
    assert rms_err["ok"] is False
    assert rms_err["error"] == "pcm_too_large"
    for use_native in (True, False):
        with pytest.raises(ValueError, match="pcm_too_large"):
            native_mod.compute_rms_envelope(
                oversize_pcm, sample_rate=8000, window_ms=100, use_native=use_native
            )

    # 5. Exact JSON float type parity on silent (0.0 / 1.0) & full-scale (1.0) PCM
    silent_pcm = b"\x00\x00" * 1600
    raw_silent = subprocess.run(  # noqa: S603
        [str(binary), "rms-envelope", "8000", "100"],
        input=silent_pcm,
        capture_output=True,
        check=False,
        timeout=10,
    )
    assert raw_silent.returncode == 0
    raw_silent_json = json.loads(raw_silent.stdout.decode("utf-8"))
    assert type(raw_silent_json["mean_rms"]) is float
    assert type(raw_silent_json["peak_rms"]) is float
    assert type(raw_silent_json["silence_ratio"]) is float
    assert all(type(v) is float for v in raw_silent_json["window_rms"])

    rust_silent = native_mod.compute_rms_envelope(silent_pcm, use_native=True)
    py_silent = native_mod.compute_rms_envelope(silent_pcm, use_native=False)
    assert _strip_backend(rust_silent) == _strip_backend(py_silent)
    assert type(rust_silent["mean_rms"]) is float
    assert type(rust_silent["silence_ratio"]) is float

    full_scale_pcm = struct.pack("<h", -32768) * 1600
    raw_full = subprocess.run(  # noqa: S603
        [str(binary), "rms-envelope", "8000", "100"],
        input=full_scale_pcm,
        capture_output=True,
        check=False,
        timeout=10,
    )
    assert raw_full.returncode == 0
    raw_full_json = json.loads(raw_full.stdout.decode("utf-8"))
    assert type(raw_full_json["mean_rms"]) is float
    assert type(raw_full_json["peak_rms"]) is float
    assert type(raw_full_json["silence_ratio"]) is float
    assert all(type(v) is float for v in raw_full_json["window_rms"])

    # 6. Lone UTF-16 surrogate parity in zwnj_audit
    surrogate_text = "سلام\ud800می\u200cروم\udfff"
    rust_surr = native_mod.zwnj_audit(surrogate_text, use_native=True)
    py_surr = native_mod.zwnj_audit(surrogate_text, use_native=False)
    assert rust_surr["backend"] == "rust"
    assert py_surr["backend"] == "python"
    assert _strip_backend(rust_surr) == _strip_backend(py_surr)


def test_stream1_owned_files_gate1_clean() -> None:
    """Gate 1: zero standalone forbidden terms across Stream 1 production and test files."""
    import re

    gate1_pattern = (
        r"\b(?:" + "bul" + "let|" + "9m" + "m|" + "para" + "bellum|" + "cart" + "ridge)\b"
    )
    gate1_re = re.compile(gate1_pattern, re.IGNORECASE)
    owned = [
        REPO_ROOT / "persiancraft" / "core" / "themes.py",
        REPO_ROOT / "persiancraft" / "providers" / "director" / "reel_remixer.py",
        REPO_ROOT / "persiancraft" / "providers" / "native_accel.py",
        REPO_ROOT / "rust" / "persiancraft-native" / "src" / "main.rs",
        REPO_ROOT / "tests" / "test_v9_phase3_c3b_reel_remixer_scdet_native.py",
    ]
    for path in owned:
        text = path.read_text(encoding="utf-8")
        assert not gate1_re.search(text), f"Gate 1 violation in {path}"
