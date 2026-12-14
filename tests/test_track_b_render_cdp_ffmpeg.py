"""Wave 5 tests for pure-stdlib ffmpeg_spec, hybrid assembly, direct-seek, audio & SFX."""

from __future__ import annotations

import importlib
import math
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FFMPEG_BIN = shutil.which("ffmpeg")
FFPROBE_BIN = shutil.which("ffprobe")


def test_ffmpeg_spec_pure_stdlib_and_locked_bt709_invariants(tmp_path: Path) -> None:
    """Verify ffmpeg_spec is pure-stdlib under python -I and -S and enforces FFmpeg 8.0 BT.709."""
    from persiancraft.providers.render.ffmpeg_spec import (
        BT709_TAIL_FILTER,
        HARDENED_FFMPEG_GLOBAL_ARGS,
        VIDEO_TRACK_TIMESCALE,
        build_bt709_vf,
        build_chrome_sandbox_flags,
        build_direct_seek_contact_sheet_cmd,
        build_h264_broadcast_encode_args,
        build_hybrid_concat_copy_cmd,
        build_hybrid_xfade_cmd,
    )

    # 1. Pure-stdlib check under python -I and python -S (Blender bundled Python compatible)
    spec_file = REPO_ROOT / "persiancraft" / "providers" / "render" / "ffmpeg_spec.py"
    p_iso = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-I",
            "-c",
            f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import persiancraft.providers.render.ffmpeg_spec; print('STDLIB_OK')",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert p_iso.returncode == 0, p_iso.stderr
    assert "STDLIB_OK" in p_iso.stdout

    p_no_site = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-S",
            "-c",
            "import importlib.util, sys; "
            f"s = importlib.util.spec_from_file_location('_fs', {str(spec_file)!r}); "
            "assert s and s.loader; m = importlib.util.module_from_spec(s); "
            "sys.modules['_fs'] = m; s.loader.exec_module(m); "
            "assert 'pydantic' not in sys.modules and 'httpcore' not in sys.modules; "
            "print('BLENDER_OK')",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert p_no_site.returncode == 0, p_no_site.stderr
    assert "BLENDER_OK" in p_no_site.stdout

    # 2. Chrome sandbox flags
    flags = build_chrome_sandbox_flags(render_port=19001)
    assert "--headless=new" in flags
    assert "--no-sandbox" not in flags
    assert "--proxy-bypass-list=127.0.0.1:19001" in flags

    # 3. BT.709 vf + even dimension enforcement
    vf_cover = build_bt709_vf(width=1080, height=1920, fps=60, scale_mode="cover")
    assert "setsar=1" in vf_cover
    assert BT709_TAIL_FILTER in vf_cover
    with pytest.raises(ValueError, match="even"):
        build_bt709_vf(width=1081, height=1920, scale_mode="cover")

    # 4. Broadcast H.264 encode args (including -profile:v high for lossless concat-copy)
    enc60 = build_h264_broadcast_encode_args(fps=60, profile="6gb_studio")
    assert enc60[enc60.index("-r") + 1] == "60"
    assert enc60[enc60.index("-profile:v") + 1] == "high"
    assert enc60[enc60.index("-video_track_timescale") + 1] == str(VIDEO_TRACK_TIMESCALE)
    assert enc60[enc60.index("-colorspace") + 1] == "bt709"
    assert enc60[enc60.index("-color_primaries") + 1] == "bt709"
    assert enc60[enc60.index("-color_trc") + 1] == "bt709"
    assert enc60[enc60.index("-color_range") + 1] == "tv"
    assert "open-gop=0" in enc60[enc60.index("-x264-params") + 1]
    assert "scenecut=0" in enc60[enc60.index("-x264-params") + 1]
    assert "-use_editlist" not in enc60

    # 4b. B5: format_concat_manifest rejects NUL/CR/LF control chars and escapes single quotes
    from persiancraft.providers.render.ffmpeg_spec import format_concat_manifest

    manifest_ok = format_concat_manifest([tmp_path / "a'b.mp4", tmp_path / "c.mp4"])
    assert "a'\\''b.mp4" in manifest_ok
    for bad_path in ("seg\x00.mp4", "seg\nfile '/etc/passwd'", "seg\rfile '/etc/passwd'"):
        with pytest.raises(ValueError, match="control characters"):
            format_concat_manifest([bad_path])

    # 5. Pattern A concat-copy command
    c_cmd = build_hybrid_concat_copy_cmd(
        tmp_path / "list.txt",
        tmp_path / "out.mp4",
        audio_path=tmp_path / "master.m4a",
    )
    assert HARDENED_FFMPEG_GLOBAL_ARGS[0] in c_cmd
    assert "-protocol_whitelist" in c_cmd and "file,pipe" in c_cmd
    assert c_cmd[c_cmd.index("-c:v") + 1] == "copy"
    assert c_cmd[c_cmd.index("-c:a") + 1] == "copy"
    assert c_cmd[c_cmd.index("-video_track_timescale") + 1] == "90000"
    assert "+faststart" in c_cmd
    assert "-use_editlist" not in c_cmd

    # 6. Pattern B xfade command (static PNG scrim with eof_action=repeat, NEVER -loop 1)
    xf_cmd = build_hybrid_xfade_cmd(
        [
            {"path": tmp_path / "s0.mp4", "duration_ms": 1200},
            {"path": tmp_path / "s1.mp4", "duration_ms": 1200, "transition": "fade"},
        ],
        tmp_path / "xf.mp4",
        width=540,
        height=960,
        fps=30,
        audio_path=tmp_path / "master.m4a",
        ass_path=tmp_path / "caps.ass",
        scrim_png_path=tmp_path / "scrim.png",
    )
    fc = xf_cmd[xf_cmd.index("-filter_complex") + 1]
    assert "xfade=transition=fade:duration=0.266667:offset=0.933333" in fc
    assert "overlay=0:H-h:format=auto:eof_action=repeat" in fc
    assert "ass=filename=" in fc and ":shaping=complex" in fc
    assert BT709_TAIL_FILTER in fc
    assert "-loop" not in xf_cmd
    assert xf_cmd[xf_cmd.index("-c:a") + 1] == "copy"
    assert xf_cmd[xf_cmd.index("-video_track_timescale") + 1] == "90000"
    assert "-use_editlist" not in xf_cmd

    with pytest.raises(ValueError, match="Unsupported xfade transition"):
        build_hybrid_xfade_cmd(
            [{"path": tmp_path / "s0.mp4", "duration_ms": 1000}],
            tmp_path / "bad.mp4",
            default_transition="fade;exec=evil",
        )

    # m2: NaN / Inf duration_ms & transition_duration_ms raise ValueError (never OverflowError)
    for bad_num in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            build_hybrid_xfade_cmd(
                [{"path": tmp_path / "s0.mp4", "duration_ms": bad_num}],
                tmp_path / "bad_dur.mp4",
            )
        with pytest.raises(ValueError, match="finite"):
            build_hybrid_xfade_cmd(
                [
                    {"path": tmp_path / "s0.mp4", "duration_ms": 1000},
                    {
                        "path": tmp_path / "s1.mp4",
                        "duration_ms": 1000,
                        "transition_duration_ms": bad_num,
                    },
                ],
                tmp_path / "bad_trans.mp4",
            )

    # 7. Direct-seek contact sheet command (-ss strictly BEFORE -i, settb=1/1000 + ASS PTS)
    ds_cmd = build_direct_seek_contact_sheet_cmd(
        [
            {"path": tmp_path / "s0.mp4", "local_seek_s": 0.4, "global_ts_s": 0.4},
            {"path": tmp_path / "s1.mp4", "local_seek_s": 0.6, "global_ts_s": 1.6},
        ],
        tmp_path / "sheet.jpg",
        cols=2,
        rows=1,
        width=540,
        height=960,
        ass_path=tmp_path / "caps.ass",
        scrim_png_path=tmp_path / "scrim.png",
    )
    ss_indices = [i for i, tok in enumerate(ds_cmd) if tok == "-ss"]
    i_indices = [i for i, tok in enumerate(ds_cmd) if tok == "-i"]
    assert len(ss_indices) == 2
    assert ss_indices[0] < i_indices[0] and ss_indices[1] < i_indices[1]
    ds_fc = ds_cmd[ds_cmd.index("-filter_complex") + 1]
    assert "settb=1/1000,setpts=PTS-STARTPTS+0.400/TB,ass=filename=" in ds_fc
    assert ":shaping=complex,setpts=PTS-STARTPTS,scale=" in ds_fc
    assert "concat=n=2:v=1:a=0,tile=2x1:" in ds_fc
    assert "-loop" not in ds_cmd


@pytest.mark.skipif(
    FFMPEG_BIN is None or FFPROBE_BIN is None, reason="ffmpeg/ffprobe required"
)
def test_hybrid_concat_copy_xfade_and_deferred_plate_normalize_real_ffmpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real FFmpeg tests for Pattern A concat-copy, Pattern B xfade, and deferred plate encode."""
    from persiancraft.core.domain import BeatSpec, ProjectMeta, ProjectSpecV1
    from persiancraft.pipeline.media_qa import MediaExpectations, run_media_qa
    from persiancraft.providers.audio.master import (
        FfmpegTwoPassAudioMaster,
        parse_loudnorm_pass1_json,
    )
    from persiancraft.providers.render import plate_mux
    from persiancraft.providers.render.ass_captions import build_ass_subtitles, write_ass_subtitles
    from persiancraft.providers.render.cdp_ffmpeg import (
        assemble_hybrid_segments_concat_copy,
        assemble_hybrid_segments_xfade,
        ensure_bottom_gradient_scrim_png,
    )
    from persiancraft.providers.render.plate_mux import normalize_video_plate

    assert FFMPEG_BIN is not None and FFPROBE_BIN is not None

    # Generate 2 raw 1.0s clips and normalize them to identical silent 30fps BT.709 90k segments
    seg_paths: list[Path] = []
    for idx, color in enumerate(("#1d4ed8", "#047857")):
        raw_mp4 = tmp_path / f"raw_{idx}.mp4"
        subprocess.run(  # noqa: S603
            [
                FFMPEG_BIN,
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"color=c={color}:s=360x640:r=30:d=1.0",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(raw_mp4),
            ],
            check=True,
            capture_output=True,
            timeout=30,
        )
        norm_mp4 = tmp_path / f"seg_{idx}.mp4"
        normalize_video_plate(
            raw_mp4,
            norm_mp4,
            fps=30,
            width=360,
            height=640,
            n_frames=30,
            profile="4gb_safe",
            ffmpeg_bin=FFMPEG_BIN,
            ffprobe_bin=FFPROBE_BIN,
        )
        seg_paths.append(norm_mp4)

    # Single-pass audio master with post-loudnorm apad=whole_dur=2.000 -> .m4a (+faststart)
    raw_voice = tmp_path / "voice.wav"
    subprocess.run(  # noqa: S603
        [
            FFMPEG_BIN,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.8",
            "-ac",
            "2",
            str(raw_voice),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="hyb_aud", title="تست هیبرید"),
        beats=[BeatSpec(id="b1", index=0, is_hook=True, display_text="سلام", tts_text="سلام")],
    )
    master = FfmpegTwoPassAudioMaster()
    p1 = master.build_pass1_analysis_args(raw_voice, spec, min_duration_s=2.0)
    p1[0] = FFMPEG_BIN
    r1 = subprocess.run(p1, capture_output=True, text=True, check=True, timeout=30)  # noqa: S603
    measured = parse_loudnorm_pass1_json(r1.stderr)
    master_m4a = tmp_path / "master.m4a"
    p2 = master.build_master_ffmpeg_args(
        raw_voice,
        master_m4a,
        spec,
        measured_loudnorm=measured,
        min_duration_s=2.0,
    )
    p2[0] = FFMPEG_BIN
    af_p2 = p2[p2.index("-af") + 1]
    assert af_p2.index("loudnorm=") < af_p2.index("apad=whole_dur=2.000")
    assert "sample_fmts=s32" not in af_p2
    assert "-movflags" in p2 and "+faststart" in p2
    subprocess.run(p2, capture_output=True, text=True, check=True, timeout=30)  # noqa: S603
    assert master_m4a.is_file() and master_m4a.stat().st_size > 0

    # Pattern A: hybrid concat-copy + -c:a copy passes media QA
    concat_out = tmp_path / "hybrid_concat.mp4"
    res_a = assemble_hybrid_segments_concat_copy(
        seg_paths, master_m4a, concat_out, ffmpeg_bin=FFMPEG_BIN
    )
    assert res_a["mode"] == "hybrid_concat_copy"
    assert res_a["audio_stream_copy"] is True
    qa_a = run_media_qa(
        concat_out,
        MediaExpectations(
            width=360,
            height=640,
            fps=30.0,
            duration_s=2.0,
            target_lufs=None,
            allowed_tail_silence_from_s=0.75,
        ),
        ffmpeg_bin=FFMPEG_BIN,
        ffprobe_bin=FFPROBE_BIN,
    )
    assert qa_a["verdict"] == "PASS", qa_a["checks"]

    # Pattern B: hybrid xfade + static PNG scrim (no -loop 1) + global RTL ASS + -c:a copy
    scrim_png = ensure_bottom_gradient_scrim_png(360, 640, tmp_path / "scrim")
    ass_text = build_ass_subtitles(
        {"words": [{"word": "سلام", "display_word": "سلام", "start_ms": 0, "end_ms": 1500}]},
        {"width": 360, "height": 640, "fps": 30},
    )
    ass_file = write_ass_subtitles(ass_text, tmp_path / "global.ass")
    xfade_out = tmp_path / "hybrid_xfade.mp4"
    res_b = assemble_hybrid_segments_xfade(
        [
            {"path": seg_paths[0], "duration_ms": 1100},
            {
                "path": seg_paths[1],
                "duration_ms": 1100,
                "transition": "fade",
                "transition_duration_ms": 200,
            },
        ],
        master_m4a,
        xfade_out,
        ass_path=ass_file,
        scrim_png_path=scrim_png,
        width=360,
        height=640,
        fps=30,
        preset="ultrafast",
        ffmpeg_bin=FFMPEG_BIN,
    )
    assert res_b["mode"] == "hybrid_xfade"
    assert res_b["audio_stream_copy"] is True
    qa_b = run_media_qa(
        xfade_out,
        MediaExpectations(
            width=360,
            height=640,
            fps=30.0,
            duration_s=2.0,
            target_lufs=None,
            allowed_tail_silence_from_s=0.75,
        ),
        ffmpeg_bin=FFMPEG_BIN,
        ffprobe_bin=FFPROBE_BIN,
    )
    assert qa_b["verdict"] == "PASS", qa_b["checks"]

    # Zero double libx264: normalize_video_plate(..., defer_encode=True) skips ffmpeg entirely
    deferred_out = tmp_path / "deferred.mp4"
    orig_atomic = plate_mux._run_ffmpeg_atomic

    def _forbid_encode(*_a: Any, **_kw: Any) -> Path:
        raise AssertionError("defer_encode=True must never run intermediate libx264 encode!")

    with monkeypatch.context() as mp:
        mp.setattr(plate_mux, "_run_ffmpeg_atomic", _forbid_encode)
        res_def = normalize_video_plate(
            seg_paths[0],
            deferred_out,
            fps=30,
            width=360,
            height=640,
            defer_encode=True,
            ffprobe_bin=FFPROBE_BIN,
        )
        assert res_def == deferred_out and deferred_out.is_file()
        # Same-path defer_encode returns cleanly without copy
        assert (
            normalize_video_plate(
                deferred_out,
                deferred_out,
                fps=30,
                width=360,
                height=640,
                defer_encode=True,
                ffprobe_bin=FFPROBE_BIN,
            )
            == deferred_out
        )
        # Audio-only MP4/M4A container rejected by defer_encode=True
        with pytest.raises(RuntimeError, match="no decodable video stream"):
            normalize_video_plate(
                master_m4a,
                tmp_path / "bad_def.mp4",
                fps=30,
                width=360,
                height=640,
                defer_encode=True,
                ffprobe_bin=FFPROBE_BIN,
            )
    assert plate_mux._run_ffmpeg_atomic is orig_atomic


def test_sfx_bus_governor_eviction_inplace_tanh_and_sfx_vault_bounded_wav_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify sfx_bus governor cache hook, in-place float32 tanh, and bounded sfx_vault read."""
    from persiancraft.core.db import Database
    from persiancraft.core.governor import ResourceGovernor
    from persiancraft.core.settings import Settings
    from persiancraft.providers.audio import sfx_bus
    from persiancraft.providers.audio.sfx_vault import SfxVault

    sfx_bus.clear_sfx_decode_cache()
    cue_wav = tmp_path / "cue.wav"
    sfx_bus.write_float32_stereo_wav(cue_wav, [(0.25, -0.25)] * 480, sample_rate=48000)

    settings = Settings(env="test", data_dir=tmp_path / "data", assets_dir=tmp_path / "assets")
    db = Database(settings.resolved_db_path())
    gov = ResourceGovernor(settings, db)
    assert sfx_bus.register_sfx_cache_with_governor(gov) is True
    assert sfx_bus.register_sfx_cache_with_governor(object()) is False

    out_wav = tmp_path / "bus.wav"
    sfx_bus.mix_sfx_bus(
        [{"path": cue_wav, "beat_start_ms": 0.0}],
        total_duration_ms=20.0,
        output_wav=out_wav,
        governor=gov,
    )
    assert len(sfx_bus._SFX_DECODE_CACHE) == 1
    evicted = gov.evict_warm_caches()
    assert "sfx_decode_cache" in evicted
    assert len(sfx_bus._SFX_DECODE_CACHE) == 0

    # In-place float32 tanh with real NumPy: returns exact same array buffer, float32 dtype
    np_mod: Any = None
    try:
        np_mod = importlib.import_module("numpy")
    except ImportError:
        np_mod = None
    if np_mod is not None:
        buf = np_mod.asarray([[0.5, -0.5], [float("nan"), 1.2]], dtype=np_mod.float32)
        res = sfx_bus._finalize_sfx_bus_numpy(np_mod, buf, 0.95)
        assert res is buf
        assert res.dtype == np_mod.float32
        assert res[0, 0] == pytest.approx(0.95 * math.tanh(0.5 / 0.95), abs=1e-5)
        assert res[1, 0] == 0.0

    # SfxVault._validate_normalized_wav uses bounded header reads, NEVER Path.read_bytes()
    def _forbid_read_bytes(self: Path) -> bytes:
        raise AssertionError("Path.read_bytes() must not be called on normalized WAVs!")

    monkeypatch.setattr(Path, "read_bytes", _forbid_read_bytes)
    assert SfxVault._validate_normalized_wav(cue_wav) is True

    # Multi-chunk WAV (JUNK + WAVE_FORMAT_EXTENSIBLE 40B fmt + data) passes bounded walk
    ext_wav = tmp_path / "ext_junk.wav"
    junk_body = b"\x00" * 16
    ext_fmt = struct.pack(
        "<HHIIHHHHI16s",
        0xFFFE,
        2,
        48000,
        48000 * 8,
        8,
        32,
        22,
        32,
        3,
        b"\x03\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71",
    )
    pcm = struct.pack("<ff", 0.1, -0.1)
    body = (
        b"WAVE"
        + b"JUNK"
        + struct.pack("<I", len(junk_body))
        + junk_body
        + b"fmt "
        + struct.pack("<I", len(ext_fmt))
        + ext_fmt
        + b"data"
        + struct.pack("<I", len(pcm))
        + pcm
    )
    with ext_wav.open("wb") as fh:
        fh.write(b"RIFF" + struct.pack("<I", len(body)) + body)
    assert SfxVault._validate_normalized_wav(ext_wav) is True

    # Truncated WAV (declared data > file size) fails closed
    trunc_wav = tmp_path / "trunc.wav"
    with trunc_wav.open("wb") as fh:
        fh.write(
            struct.pack(
                "<4sI4s4sIHHIIHH4sI",
                b"RIFF",
                1000,
                b"WAVE",
                b"fmt ",
                16,
                3,
                2,
                48000,
                48000 * 8,
                8,
                32,
                b"data",
                800,
            )
            + b"\x00" * 8
        )
    assert SfxVault._validate_normalized_wav(trunc_wav) is False


@pytest.mark.skipif(
    FFMPEG_BIN is None or FFPROBE_BIN is None, reason="ffmpeg/ffprobe required"
)
def test_wave5_b1_m4_no_audio_plate_mixed_pattern_a_concat_and_still_image_ass_sheet(
    tmp_path: Path,
) -> None:
    """B1: no_audio plate + High profile concat-copy; M4: still-image ASS sheet settb=1/1000."""
    import json

    from persiancraft.core.settings import Settings
    from persiancraft.pipeline.media_qa import MediaExpectations, run_media_qa
    from persiancraft.providers.render.ass_captions import build_ass_subtitles, write_ass_subtitles
    from persiancraft.providers.render.cdp_ffmpeg import (
        Chrome158CdpFfmpegBackend,
        assemble_hybrid_segments_concat_copy,
        build_video_plate_ffmpeg_args,
        ensure_bottom_gradient_scrim_png,
    )
    from persiancraft.providers.render.ffmpeg_spec import build_direct_seek_contact_sheet_cmd
    from persiancraft.providers.render.plate_mux import normalize_video_plate

    assert FFMPEG_BIN is not None and FFPROBE_BIN is not None

    # 1. Unit check: build_video_plate_ffmpeg_args(..., no_audio=True) omits anullsrc/-c:a/-shortest
    no_aud_cmd = build_video_plate_ffmpeg_args(
        [{"path": tmp_path / "dummy.mp4", "duration_ms": 1000}],
        tmp_path / "silent_plate.mp4",
        width=360,
        height=640,
        fps=30,
        no_audio=True,
    )
    assert "anullsrc" not in " ".join(no_aud_cmd)
    assert "-an" in no_aud_cmd
    assert "-c:a" not in no_aud_cmd
    assert "-shortest" not in no_aud_cmd
    assert no_aud_cmd.count("-map") == 1
    assert no_aud_cmd[no_aud_cmd.index("-map") + 1] == "[vout]"
    assert no_aud_cmd[no_aud_cmd.index("-profile:v") + 1] == "high"
    assert "+faststart" in no_aud_cmd

    # 2. Real offline FFmpeg: mix execute_video_plate_render(..., no_audio=True) segment +
    #    1-stream silent segment via Pattern A assemble_hybrid_segments_concat_copy
    assets = tmp_path / "assets"
    plates_dir = assets / "plates"
    plates_dir.mkdir(parents=True, exist_ok=True)
    raw_a = plates_dir / "raw_a.mp4"
    raw_b = tmp_path / "raw_b.mp4"
    for target, color in ((raw_a, "#1d4ed8"), (raw_b, "#047857")):
        subprocess.run(  # noqa: S603
            [
                FFMPEG_BIN,
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"color=c={color}:s=360x640:r=30:d=1.0",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(target),
            ],
            check=True,
            capture_output=True,
            timeout=30,
        )

    backend = Chrome158CdpFfmpegBackend(
        Settings(env="test", data_dir=tmp_path / "data", assets_dir=assets)
    )
    seg0_plate = tmp_path / "seg0_plate_silent.mp4"
    bundle_plate = {
        "render_backend": "video_plate",
        "canvas": {"width": 360, "height": 640, "fps": 30},
        "word_timeline": {
            "words": [{"word": "سلام", "display_word": "سلام", "start_ms": 0, "end_ms": 900}]
        },
        "beats": [
            {
                "id": "b1",
                "target_duration_ms": 1000,
                "visual_mode": "video_plate",
                "scene_props": {"video_plate_url": "plates/raw_a.mp4", "hud_mode": "ass_only"},
            }
        ],
    }
    backend.execute_video_plate_render(
        bundle_plate,
        seg0_plate,
        assets_root=assets,
        profile="4gb_safe",
        no_audio=True,
    )
    # Also verify bundle_payload["no_audio"] = True resolves effective_no_audio=True
    seg0_from_bundle = tmp_path / "seg0_bundle_no_audio.mp4"
    backend.execute_video_plate_render(
        {**bundle_plate, "no_audio": True},
        seg0_from_bundle,
        assets_root=assets,
        profile="4gb_safe",
    )

    for silent_seg in (seg0_plate, seg0_from_bundle):
        probe_p = subprocess.run(  # noqa: S603
            [
                FFPROBE_BIN,
                "-v",
                "error",
                "-show_streams",
                "-of",
                "json",
                str(silent_seg),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        streams = json.loads(probe_p.stdout)["streams"]
        assert len(streams) == 1, f"Expected 1 video-only stream, got {streams}"
        assert streams[0]["codec_type"] == "video"
        assert streams[0]["codec_name"] == "h264"
        assert streams[0]["profile"] == "High"

    # Segment 1: 1-stream silent normalized segment (same BT.709 / High / 90k / 0.5s-GOP)
    seg1_silent = tmp_path / "seg1_silent.mp4"
    normalize_video_plate(
        raw_b,
        seg1_silent,
        fps=30,
        width=360,
        height=640,
        n_frames=30,
        profile="4gb_safe",
        ffmpeg_bin=FFMPEG_BIN,
        ffprobe_bin=FFPROBE_BIN,
    )

    master_m4a = tmp_path / "mixed_master.m4a"
    subprocess.run(  # noqa: S603
        [
            FFMPEG_BIN,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2.0",
            "-ac",
            "2",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(master_m4a),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )

    mixed_out = tmp_path / "mixed_pattern_a.mp4"
    res_mix = assemble_hybrid_segments_concat_copy(
        [seg0_plate, seg1_silent],
        master_m4a,
        mixed_out,
        ffmpeg_bin=FFMPEG_BIN,
    )
    assert res_mix["mode"] == "hybrid_concat_copy"
    assert res_mix["segment_count"] == 2
    qa_mix = run_media_qa(
        mixed_out,
        MediaExpectations(width=360, height=640, fps=30.0, duration_s=2.0, target_lufs=None),
        ffmpeg_bin=FFMPEG_BIN,
        ffprobe_bin=FFPROBE_BIN,
    )
    assert qa_mix["verdict"] == "PASS", qa_mix["checks"]

    # 3. M4: Real FFmpeg still-image (image2) contact sheet with settb=1/1000 + ASS at 0.420s
    still_png = ensure_bottom_gradient_scrim_png(360, 640, tmp_path / "still")
    ass_txt = build_ass_subtitles(
        {"words": [{"word": "تست", "display_word": "تست", "start_ms": 400, "end_ms": 450}]},
        {"width": 360, "height": 640, "fps": 30},
    )
    ass_path = write_ass_subtitles(ass_txt, tmp_path / "still.ass")
    sheet_png = tmp_path / "still_sheet.png"
    sheet_cmd = build_direct_seek_contact_sheet_cmd(
        [{"path": still_png, "local_seek_s": 0.0, "global_ts_s": 0.420}],
        sheet_png,
        cols=1,
        rows=1,
        width=360,
        height=640,
        ass_path=ass_path,
        frame_format="png",
        ffmpeg_bin=FFMPEG_BIN,
    )
    assert "settb=1/1000,setpts=PTS-STARTPTS+0.420/TB,ass=filename=" in (
        sheet_cmd[sheet_cmd.index("-filter_complex") + 1]
    )
    proc_sheet = subprocess.run(  # noqa: S603
        sheet_cmd, capture_output=True, text=True, check=False, timeout=30
    )
    assert proc_sheet.returncode == 0, proc_sheet.stderr
    assert sheet_png.is_file() and sheet_png.stat().st_size > 100


@pytest.mark.skipif(
    FFMPEG_BIN is None or FFPROBE_BIN is None, reason="ffmpeg/ffprobe required"
)
def test_wave5_m6_m1_hybrid_assembly_security_and_defer_encode_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M6: symlink/hud_overlay/allowed_roots guards; m1: defer_encode symlink/dims/container/len."""
    from persiancraft.providers.render import plate_mux
    from persiancraft.providers.render.cdp_ffmpeg import (
        VideoPlateRenderError,
        assemble_hybrid_segments_concat_copy,
        assemble_hybrid_segments_xfade,
        ensure_bottom_gradient_scrim_png,
    )
    from persiancraft.providers.render.plate_mux import normalize_video_plate

    assert FFMPEG_BIN is not None and FFPROBE_BIN is not None

    allowed_root = tmp_path / "allowed"
    outside_root = tmp_path / "outside"
    allowed_root.mkdir()
    outside_root.mkdir()

    # Build a valid 1.0s @ 30fps MP4 inside allowed_root and an AVI clip for container mismatch
    valid_mp4 = allowed_root / "clip_1s.mp4"
    subprocess.run(  # noqa: S603
        [
            FFMPEG_BIN,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=#1d4ed8:s=360x640:r=30:d=1.0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(valid_mp4),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    outside_mp4 = outside_root / "outside.mp4"
    outside_mp4.write_bytes(valid_mp4.read_bytes())

    valid_audio = allowed_root / "aud.m4a"
    subprocess.run(  # noqa: S603
        [
            FFMPEG_BIN,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=1.0",
            "-ac",
            "2",
            "-c:a",
            "aac",
            str(valid_audio),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    valid_ass = allowed_root / "sub.ass"
    valid_ass.write_text("[Script Info]\nScriptType: v4.00+\n", encoding="utf-8")
    valid_scrim = ensure_bottom_gradient_scrim_png(360, 640, allowed_root / "scrim")
    valid_hud = allowed_root / "hud.png"
    valid_hud.write_bytes(valid_scrim.read_bytes())

    # M6: symlinks rejected on segment, audio, ass, scrim, hud_overlay, and output paths
    sym_seg = allowed_root / "sym_seg.mp4"
    sym_seg.symlink_to(valid_mp4)
    sym_aud = allowed_root / "sym_aud.m4a"
    sym_aud.symlink_to(valid_audio)
    sym_ass = allowed_root / "sym.ass"
    sym_ass.symlink_to(valid_ass)
    sym_scrim = allowed_root / "sym_scrim.png"
    sym_scrim.symlink_to(valid_scrim)
    sym_hud = allowed_root / "sym_hud.png"
    sym_hud.symlink_to(valid_hud)
    sym_out = allowed_root / "sym_out.mp4"
    sym_out.symlink_to(allowed_root / "real_target.mp4")

    # Concat-copy M6 checks
    with pytest.raises(VideoPlateRenderError, match="symlink"):
        assemble_hybrid_segments_concat_copy(
            [sym_seg], None, allowed_root / "o.mp4", ffmpeg_bin=FFMPEG_BIN
        )
    with pytest.raises(VideoPlateRenderError, match="symlink"):
        assemble_hybrid_segments_concat_copy(
            [valid_mp4], sym_aud, allowed_root / "o.mp4", ffmpeg_bin=FFMPEG_BIN
        )
    with pytest.raises(VideoPlateRenderError, match="symlink"):
        assemble_hybrid_segments_concat_copy([valid_mp4], None, sym_out, ffmpeg_bin=FFMPEG_BIN)
    with pytest.raises(VideoPlateRenderError, match="outside allowed roots"):
        assemble_hybrid_segments_concat_copy(
            [outside_mp4],
            None,
            allowed_root / "o.mp4",
            ffmpeg_bin=FFMPEG_BIN,
            allowed_roots=[allowed_root],
        )
    with pytest.raises(VideoPlateRenderError, match="outside allowed roots"):
        assemble_hybrid_segments_concat_copy(
            [valid_mp4],
            None,
            outside_root / "o.mp4",
            ffmpeg_bin=FFMPEG_BIN,
            allowed_roots=[allowed_root],
        )

    # Xfade M6 checks (segment, audio, ass, scrim, hud_overlay, output + allowed_roots)
    base_spec = [{"path": valid_mp4, "duration_ms": 1000}]
    with pytest.raises(VideoPlateRenderError, match="symlink"):
        assemble_hybrid_segments_xfade(
            [{"path": sym_seg, "duration_ms": 1000}],
            None,
            allowed_root / "x.mp4",
            ffmpeg_bin=FFMPEG_BIN,
        )
    with pytest.raises(VideoPlateRenderError, match="symlink"):
        assemble_hybrid_segments_xfade(
            base_spec, sym_aud, allowed_root / "x.mp4", ffmpeg_bin=FFMPEG_BIN
        )
    with pytest.raises(VideoPlateRenderError, match="symlink"):
        assemble_hybrid_segments_xfade(
            base_spec, None, allowed_root / "x.mp4", ass_path=sym_ass, ffmpeg_bin=FFMPEG_BIN
        )
    with pytest.raises(VideoPlateRenderError, match="symlink"):
        assemble_hybrid_segments_xfade(
            base_spec,
            None,
            allowed_root / "x.mp4",
            scrim_png_path=sym_scrim,
            ffmpeg_bin=FFMPEG_BIN,
        )
    with pytest.raises(VideoPlateRenderError, match="symlink"):
        assemble_hybrid_segments_xfade(base_spec, None, sym_out, ffmpeg_bin=FFMPEG_BIN)
    with pytest.raises(VideoPlateRenderError, match="symlink"):
        assemble_hybrid_segments_xfade(
            base_spec,
            None,
            allowed_root / "x.mp4",
            hud_overlays=[{"path": sym_hud, "start_ms": 0, "end_ms": 500}],
            ffmpeg_bin=FFMPEG_BIN,
        )
    empty_hud = allowed_root / "empty_hud.png"
    empty_hud.write_bytes(b"")
    with pytest.raises(VideoPlateRenderError, match="empty"):
        assemble_hybrid_segments_xfade(
            base_spec,
            None,
            allowed_root / "x.mp4",
            hud_overlays=[{"path": empty_hud, "start_ms": 0, "end_ms": 500}],
            ffmpeg_bin=FFMPEG_BIN,
        )
    with pytest.raises(VideoPlateRenderError, match="missing"):
        assemble_hybrid_segments_xfade(
            base_spec,
            None,
            allowed_root / "x.mp4",
            hud_overlays=[
                {"path": allowed_root / "missing_hud.png", "start_ms": 0, "end_ms": 500}
            ],
            ffmpeg_bin=FFMPEG_BIN,
        )
    outside_hud = outside_root / "out_hud.png"
    outside_hud.write_bytes(valid_hud.read_bytes())
    with pytest.raises(VideoPlateRenderError, match="outside allowed roots"):
        assemble_hybrid_segments_xfade(
            base_spec,
            None,
            allowed_root / "x.mp4",
            hud_overlays=[{"path": outside_hud, "start_ms": 0, "end_ms": 500}],
            ffmpeg_bin=FFMPEG_BIN,
            allowed_roots=[allowed_root],
        )

    # m1: normalize_video_plate(..., defer_encode=True) guards
    # 1. Symlink input & symlink dest rejected
    with pytest.raises(ValueError, match="symlink"):
        normalize_video_plate(
            sym_seg,
            allowed_root / "def1.mp4",
            fps=30,
            width=360,
            height=640,
            defer_encode=True,
            ffprobe_bin=FFPROBE_BIN,
        )
    with pytest.raises(ValueError, match="symlink"):
        normalize_video_plate(
            valid_mp4,
            sym_out,
            fps=30,
            width=360,
            height=640,
            defer_encode=True,
            ffprobe_bin=FFPROBE_BIN,
        )

    # 2. Invalid/zero dimensions on probed video stream rejected
    with monkeypatch.context() as mp:
        mp.setattr(
            plate_mux,
            "probe_video_plate",
            lambda *_a, **_kw: {"streams": [{"codec_type": "video", "width": 0, "height": 640}]},
        )
        with pytest.raises(RuntimeError, match="invalid video dimensions"):
            normalize_video_plate(
                valid_mp4,
                allowed_root / "def_zero.mp4",
                fps=30,
                width=360,
                height=640,
                defer_encode=True,
                ffprobe_bin=FFPROBE_BIN,
            )

    # 3. Incompatible container (.avi/.webm copied onto .mp4 destination) rejected!
    avi_clip = allowed_root / "source.avi"
    subprocess.run(  # noqa: S603
        [
            FFMPEG_BIN,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=#047857:s=360x640:r=30:d=1.0",
            "-c:v",
            "mpeg4",
            str(avi_clip),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    with pytest.raises(ValueError, match="Incompatible container"):
        normalize_video_plate(
            avi_clip,
            allowed_root / "mismatched.mp4",
            fps=30,
            width=360,
            height=640,
            defer_encode=True,
            ffprobe_bin=FFPROBE_BIN,
        )

    # 4. Frame/duration sufficiency enforced when n_frames is provided (1.0s@30fps < 60 frames)
    with pytest.raises(ValueError, match="shorter than requested"):
        normalize_video_plate(
            valid_mp4,
            allowed_root / "too_short.mp4",
            fps=30,
            width=360,
            height=640,
            n_frames=60,
            defer_encode=True,
            ffprobe_bin=FFPROBE_BIN,
        )
    # Matching n_frames=30 succeeds cleanly
    ok_def = normalize_video_plate(
        valid_mp4,
        allowed_root / "ok_30f.mp4",
        fps=30,
        width=360,
        height=640,
        n_frames=30,
        defer_encode=True,
        ffprobe_bin=FFPROBE_BIN,
    )
    assert ok_def.is_file() and ok_def.stat().st_size == valid_mp4.stat().st_size


def test_pr48_fix_b_xfade_concat_timebase_and_contact_sheet_hud_zorder(
    tmp_path: Path,
) -> None:
    """Finding #2: concat->xfade normalizes 1/fps TB (real 30fps FFmpeg) & HUD z-order kept."""
    import json

    from persiancraft.providers.render.cdp_ffmpeg import assemble_hybrid_segments_xfade
    from persiancraft.providers.render.ffmpeg_spec import (
        build_direct_seek_contact_sheet_cmd,
        build_hybrid_xfade_cmd,
    )

    # 1. Deduplicated HUD PNG inputs MUST preserve per-tile z-order (tile1: B then A)
    hud_a = tmp_path / "hud_a.png"
    hud_b = tmp_path / "hud_b.png"
    clip_p = tmp_path / "clip.mp4"
    sheet_cmd = build_direct_seek_contact_sheet_cmd(
        [
            {"path": clip_p, "local_seek_s": 0.1, "global_ts_s": 0.1, "hud_overlays": [hud_a]},
            {
                "path": clip_p,
                "local_seek_s": 0.5,
                "global_ts_s": 0.5,
                "hud_overlays": [hud_b, hud_a],
            },
        ],
        tmp_path / "sheet.jpg",
        cols=2,
        rows=1,
        width=360,
        height=640,
    )
    assert sheet_cmd.count(str(hud_a)) == 1
    assert sheet_cmd.count(str(hud_b)) == 1
    sheet_fc = sheet_cmd[sheet_cmd.index("-filter_complex") + 1]
    # hud_a is [hs0] (split into [hs0_0],[hs0_1]); hud_b is [hs1]
    assert "[b1][hs1]overlay=0:0:format=auto:eof_action=repeat[bh1_0]" in sheet_fc
    assert "[bh1_0][hs0_1]overlay=0:0:format=auto:eof_action=repeat[bh1_1]" in sheet_fc

    # 2. concat=n=2:v=1:a=0 normalizes back to 1/fps timebase before downstream xfade
    seg_paths = [tmp_path / f"seg_{i}.mp4" for i in range(3)]
    cmd_specs = [
        {"path": seg_paths[0], "duration_ms": 1000, "loop": False, "transition": "none"},
        {
            "path": seg_paths[1],
            "duration_ms": 1000,
            "loop": False,
            "transition": "none",
            "transition_duration_ms": 0,
        },
        {
            "path": seg_paths[2],
            "duration_ms": 1000,
            "loop": False,
            "transition": "fade",
            "transition_duration_ms": 300,
        },
    ]
    xf_cmd = build_hybrid_xfade_cmd(
        cmd_specs,
        tmp_path / "hard_cut_then_fade.mp4",
        width=360,
        height=640,
        fps=30,
    )
    xf_fc = xf_cmd[xf_cmd.index("-filter_complex") + 1]
    assert "[xs0][xs1]concat=n=2:v=1:a=0,fps=30,settb=1/30,setpts=PTS-STARTPTS[xf1]" in xf_fc
    assert "[xf1][xs2]xfade=transition=fade:duration=0.300000:offset=1.700000[xf2]" in xf_fc

    # 3. REAL FFmpeg 30fps execution: 3 segments (hard cut seg0->seg1, fade seg1->seg2)
    if FFMPEG_BIN is not None and FFPROBE_BIN is not None:
        colors = ("#1D4ED8", "#15803D", "#B91C1C")
        for seg_p, col in zip(seg_paths, colors, strict=True):
            subprocess.run(  # noqa: S603
                [
                    FFMPEG_BIN,
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    f"color=c={col}:s=360x640:r=30:d=1.0",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-pix_fmt",
                    "yuv420p",
                    str(seg_p),
                ],
                check=True,
                capture_output=True,
                timeout=30,
            )
        out_mp4 = tmp_path / "real_30fps_cut_then_fade.mp4"
        res = assemble_hybrid_segments_xfade(
            cmd_specs,
            None,
            out_mp4,
            width=360,
            height=640,
            fps=30,
            profile="4gb_safe",
            preset="ultrafast",
            ffmpeg_bin=FFMPEG_BIN,
            allowed_roots=[tmp_path],
        )
        assert out_mp4.is_file() and res["bytes"] > 500
        probe = subprocess.run(  # noqa: S603
            [
                FFPROBE_BIN,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=avg_frame_rate,pix_fmt,color_space,duration",
                "-of",
                "json",
                str(out_mp4),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        v_stream = json.loads(probe.stdout)["streams"][0]
        assert v_stream["avg_frame_rate"] == "30/1"
        assert v_stream["pix_fmt"] == "yuv420p"
        assert v_stream["color_space"] == "bt709"
        assert abs(float(v_stream["duration"]) - 2.70) <= 0.08


