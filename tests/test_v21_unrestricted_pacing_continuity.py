"""PersianCraft v2.1 Hardening Track P1B TDD tests:
- Opt-in unrestricted license settings & bria_min_free_ram_gib bounds
- CommercialMattingProvider & StillOnnxMattingWorker bria-rmbg-2.0 opt-in with RAM safety guard
- MmsOnnxQ8Aligner & PATCH /api/v1/plugins/{id} opt-in via unrestricted_licenses
- ProjectLinter R19_CONTINUITY_BIBLE & R20_SCENE_VARIETY_PACING (WARN severity)
- Zero-dep FFmpeg build_smart_pacing_filter bounds, filtergraph opt-in, & live FFmpeg execution
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import types
import wave
import zlib
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from persiancraft.api.app import create_app
from persiancraft.compositor.linter import ProjectLinter
from persiancraft.core.container import build_container
from persiancraft.core.db import Database
from persiancraft.core.domain import (
    AudioConfigSpec,
    BeatSpec,
    DisclosureProfile,
    ProjectMeta,
    ProjectSpecV1,
    VoiceProvenance,
)
from persiancraft.core.governor import (
    InsufficientResourcesError,
    ResourceGovernor,
    ResourceSnapshot,
)
from persiancraft.core.persian_tones import PersianTonePreset, list_tone_presets
from persiancraft.core.settings import Settings
from persiancraft.providers.aligner.adapters import MmsOnnxQ8Aligner
from persiancraft.providers.media import matting as matting_mod
from persiancraft.providers.media.matting import (
    ALLOWED_MATTING_MODELS,
    BLOCKED_MATTING_MODELS,
    CommercialMattingProvider,
    _detect_available_ram_gib,
)
from persiancraft.workers.mms_align import (
    MMS_CTC_VOCAB,
    MMS_DEFAULT_VOCAB_MAP,
    MmsAlignValidationError,
    align_audio_file_mms,
    ctc_viterbi_align,
    load_audio_mono_16k_f32,
    romanize_persian_for_mms,
)
from persiancraft.workers.mms_align import (
    main as mms_align_main,
)
from persiancraft.workers.onnx_matting import (
    MattingValidationError,
    StillOnnxMattingWorker,
    compute_matting_cache_key,
)
from persiancraft.workers.onnx_matting import (
    main as onnx_matting_main,
)


def _make_png_bytes(
    width: int, height: int, *, rgba: tuple[int, int, int, int] = (20, 40, 80, 255)
) -> bytes:
    """Create a valid minimal RGBA PNG using stdlib zlib (zero external deps)."""
    r, g, b, a = rgba
    raw = (b"\x00" + bytes([r, g, b, a]) * width) * height

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw, level=6))
        + _chunk(b"IEND", b"")
    )


def _make_test_settings(tmp_path: Path, *, unrestricted_licenses: bool = False) -> Settings:
    repo_root = Path(__file__).resolve().parents[1]
    return Settings(
        env="test",
        auth_disabled_in_tests=True,
        base_dir=repo_root,
        config_dir=repo_root / "config",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        unrestricted_licenses=unrestricted_licenses,
    )


def _make_project(
    beats: list[BeatSpec],
    *,
    aspect_ratio: str = "9:16",
    format_profile: str = "shorts",
    extensions: dict[str, Any] | None = None,
) -> ProjectSpecV1:
    return ProjectSpecV1(
        project_meta=ProjectMeta(
            id="proj_v21_test",
            title="تست پیوستگی و ریتم",
            lang="fa",
            aspect_ratio=aspect_ratio,  # type: ignore[arg-type]
            format_profile=format_profile,  # type: ignore[arg-type]
        ),
        beats=beats,
        audio_config=AudioConfigSpec(
            voice_provider="elevenlabs_rest",
            voice_id="custom_fa_clone_01",
            model_id="eleven_v4_turbo",
        ),
        disclosure=DisclosureProfile(
            voice_provenance=VoiceProvenance.OWN_CLONE,
            studio_disclosure_confirmed=True,
        ),
        extensions=extensions or {},
    )


# ---------------------------------------------------------------------------
# 1. Opt-In Unrestricted-License Settings & bria_min_free_ram_gib Bounds
# ---------------------------------------------------------------------------


def test_settings_unrestricted_licenses_default_env_and_bria_ram_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PERSIANCRAFT_UNRESTRICTED_LICENSES", raising=False)
    monkeypatch.delenv("PERSIANCRAFT_BRIA_MIN_FREE_RAM_GIB", raising=False)

    default_settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert default_settings.unrestricted_licenses is True
    assert default_settings.bria_min_free_ram_gib == pytest.approx(3.5)

    monkeypatch.setenv("PERSIANCRAFT_UNRESTRICTED_LICENSES", "false")
    monkeypatch.setenv("PERSIANCRAFT_BRIA_MIN_FREE_RAM_GIB", "4.25")
    env_settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert env_settings.unrestricted_licenses is False
    assert env_settings.bria_min_free_ram_gib == pytest.approx(4.25)

    assert Settings(_env_file=None, bria_min_free_ram_gib=1.0).bria_min_free_ram_gib == 1.0  # type: ignore[call-arg]
    assert Settings(_env_file=None, bria_min_free_ram_gib=64.0).bria_min_free_ram_gib == 64.0  # type: ignore[call-arg]

    for invalid_ram in (0.99, 0.0, -2.0, 64.01, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, bria_min_free_ram_gib=invalid_ram)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# 2. RAM-Tiered ONNX Matting & Single-Read / os.link CAS (Provider + Worker)
# ---------------------------------------------------------------------------


def test_ram_tiered_matting_safety_aliases_single_read_and_hardlink_cas(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = CommercialMattingProvider()
    assert set(ALLOWED_MATTING_MODELS) == {
        "modnet",
        "birefnet-general-lite",
        "ben2",
        "rmbg-2.0",
    }
    assert BLOCKED_MATTING_MODELS == {}

    # _detect_available_ram_gib reads /proc/meminfo MemAvailable KiB -> GiB and fails closed to 0.0
    fake_meminfo = tmp_path / "meminfo"
    fake_meminfo.write_text(
        "MemTotal:        6291456 kB\nMemFree:          524288 kB\nMemAvailable:    4194304 kB\n",
        encoding="utf-8",
    )
    assert _detect_available_ram_gib(fake_meminfo) == pytest.approx(4.0)
    assert _detect_available_ram_gib(tmp_path / "nonexistent_meminfo") == 0.0

    # Live probe returning 2.0 GiB -> 4gb_safe requires allow_4gb_override, and 6gb_studio/override
    # MUST fail closed with ram_insufficient_for_rmbg
    monkeypatch.setattr(matting_mod, "_detect_available_ram_gib", lambda: 2.0)
    with pytest.raises(ValueError, match="allow_4gb_override"):
        provider.select_model("4gb_safe", requested_model="bria-rmbg-2.0")
    with pytest.raises(ValueError, match="ram_insufficient"):
        provider.select_model(
            "4gb_safe", requested_model="bria-rmbg-2.0", allow_4gb_override=True
        )
    with pytest.raises(ValueError, match="ram_insufficient"):
        provider.select_model("6gb_studio", requested_model="bria-rmbg-2.0")
    low_validate = provider.validate_asset(
        "cutouts/hero.png",
        {"runtime_profile": "6gb_studio", "model": "rmbg-2.0"},
    )
    assert low_validate["valid"] is False
    assert any("ram_insufficient" in err for err in low_validate["errors"])

    # Low explicit available_ram_gib -> fail closed
    with pytest.raises(ValueError, match="ram_insufficient"):
        provider.select_model(
            "6gb_studio",
            requested_model="rmbg-2.0",
            available_ram_gib=2.8,
            bria_min_free_ram_gib=3.5,
        )

    # Live probe returning 4.0 GiB on 6gb_studio -> rmbg-2.0 unlocked with zero license opt-in!
    monkeypatch.setattr(matting_mod, "_detect_available_ram_gib", lambda: 4.0)
    unlocked_6gb = provider.select_model("6gb_studio", requested_model="bria-rmbg-2.0")
    assert unlocked_6gb["model_id"] == "rmbg-2.0"
    assert unlocked_6gb["onnx_cpu_mem_arena"] is False
    assert unlocked_6gb["onnx_mem_pattern"] is False
    assert unlocked_6gb["requires_subprocess"] is True

    # Auto-selection by live RAM on 6gb_studio: >=3.5 rmbg-2.0, >=2.5 birefnet/ben2, <2.5 modnet
    assert provider.select_model("6gb_studio", available_ram_gib=4.0)["model_id"] == "rmbg-2.0"
    assert (
        provider.select_model("6gb_studio", available_ram_gib=3.0)["model_id"]
        == "birefnet-general-lite"
    )
    assert provider.select_model("6gb_studio", available_ram_gib=2.0)["model_id"] == "modnet"

    # Unknown variants rejected cleanly
    with pytest.raises(ValueError, match="Unknown matting model"):
        provider.select_model("6gb_studio", requested_model="BRIA-RMBG-1.4")

    # validate_asset validates technical RAM bounds
    assert (
        provider.validate_asset(
            "cutouts/hero.png",
            {"runtime_profile": "6gb_studio", "model": "bria-rmbg-2.0", "available_ram_gib": 2.0},
        )["valid"]
        is False
    )
    valid_high = provider.validate_asset(
        "cutouts/hero.png",
        {"runtime_profile": "6gb_studio", "model": "bria-rmbg-2.0", "available_ram_gib": 4.2},
    )
    assert valid_high["valid"] is True
    assert valid_high["selected_model"]["model_id"] == "rmbg-2.0"

    # StillOnnxMattingWorker CAS key normalization + os.link materialization + 0o600 perms
    src_img = tmp_path / "portrait.png"
    src_bytes = _make_png_bytes(32, 32)
    src_img.write_bytes(src_bytes)
    out_png = _make_png_bytes(32, 32, rgba=(15, 25, 35, 200))
    seen: list[dict[str, Any]] = []

    def _fake_infer(_raw: bytes, info: dict[str, Any]) -> bytes:
        seen.append(dict(info))
        return out_png

    # Alias normalizes to canonical rmbg-2.0 cache key
    assert compute_matting_cache_key(src_bytes, "bria-rmbg-2.0") == compute_matting_cache_key(
        src_bytes, "rmbg-2.0"
    )
    assert compute_matting_cache_key(src_bytes, "rmbg-2.0").startswith("matting_rmbg-2.0_")
    for bad_id in ("../evil", "a..b", ".hidden", "trail."):
        with pytest.raises(MattingValidationError):
            compute_matting_cache_key(src_bytes, bad_id)

    worker_6gb = StillOnnxMattingWorker(
        cache_dir=tmp_path / "cas",
        runtime_profile="6gb_studio",
        inference_fn=_fake_infer,
    )

    # Low live RAM (2.0 GiB) blocks rmbg-2.0 on both profiles
    monkeypatch.setattr(matting_mod, "_detect_available_ram_gib", lambda: 2.0)
    with pytest.raises(MattingValidationError, match="ram_insufficient"):
        worker_6gb.matte_still(src_img, requested_model="bria-rmbg-2.0")

    # CLI fails closed with exit 2 when live RAM is 2.0 GiB
    rc_low_ram = onnx_matting_main(
        [
            "--input",
            str(src_img),
            "--cache-dir",
            str(tmp_path / "cli_cas"),
            "--profile",
            "6gb_studio",
            "--model",
            "rmbg-2.0",
        ]
    )
    assert rc_low_ram == 2

    # Sufficient live RAM (4.0 GiB) unlocks rmbg-2.0 & hardlinks output_path to CAS PNG
    monkeypatch.setattr(matting_mod, "_detect_available_ram_gib", lambda: 4.0)
    linked_out = tmp_path / "exports" / "hero_rmbg.png"
    res = worker_6gb.matte_still(src_img, requested_model="bria-rmbg-2.0", output_path=linked_out)
    assert res["ok"] is True
    assert res["model_id"] == "rmbg-2.0"
    assert res["onnx_cpu_mem_arena"] is False
    assert seen[-1]["onnx_cpu_mem_arena"] is False
    cas_png = (tmp_path / "cas") / f"{res['cache_key']}.png"
    assert (cas_png.stat().st_mode & 0o777) == 0o400
    assert os.path.samefile(linked_out, cas_png)

    # CLI honors --bria-min-free-ram-gib and Settings().bria_min_free_ram_gib
    rc_flag_deny = onnx_matting_main(
        [
            "--input",
            str(src_img),
            "--cache-dir",
            str(tmp_path / "cli_cas2"),
            "--profile",
            "6gb_studio",
            "--model",
            "rmbg-2.0",
            "--bria-min-free-ram-gib",
            "4.5",
        ]
    )
    assert rc_flag_deny == 2

    monkeypatch.setenv("PERSIANCRAFT_BRIA_MIN_FREE_RAM_GIB", "4.5")
    rc_env_deny = onnx_matting_main(
        [
            "--input",
            str(src_img),
            "--cache-dir",
            str(tmp_path / "cli_cas3"),
            "--profile",
            "6gb_studio",
            "--model",
            "rmbg-2.0",
        ]
    )
    assert rc_env_deny == 2


@pytest.mark.asyncio
async def test_matte_still_governed_enforces_ram_and_eliminates_double_disk_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src_img = tmp_path / "gov_portrait.png"
    src_img.write_bytes(_make_png_bytes(16, 16))
    out_png = _make_png_bytes(16, 16, rgba=(10, 20, 30, 255))
    infer_calls = 0

    def _infer(_raw: bytes, _info: dict[str, Any]) -> bytes:
        nonlocal infer_calls
        infer_calls += 1
        return out_png

    def _make_gov(name: str, free_ram_gib: float) -> tuple[ResourceGovernor, Database]:
        cfg = _make_test_settings(tmp_path / name, unrestricted_licenses=True)
        cfg.resolved_data_dir().mkdir(parents=True, exist_ok=True)
        db = Database(cfg.resolved_db_path())
        snap = ResourceSnapshot(
            total_ram_mib=6144.0,
            free_ram_mib=round(free_ram_gib * 1024.0, 2),
            free_ram_gib=free_ram_gib,
            total_disk_gib=50.0,
            free_disk_gib=25.0,
            probed_path=str(cfg.resolved_data_dir()),
            captured_at="2026-12-12T00:00:00Z",
        )
        return ResourceGovernor(cfg, db, snapshot_provider=lambda _p: snap), db

    # Even if host /proc/meminfo reports 4.0 GiB, a governor reporting 2.0 GiB MUST block rmbg-2.0
    monkeypatch.setattr(matting_mod, "_detect_available_ram_gib", lambda: 4.0)
    low_gov, low_db = _make_gov("gov_low", free_ram_gib=2.0)
    ok_gov, ok_db = _make_gov("gov_ok", free_ram_gib=4.2)
    worker = StillOnnxMattingWorker(
        cache_dir=tmp_path / "gov_bria_cas",
        runtime_profile="6gb_studio",
        inference_fn=_infer,
    )
    try:
        with pytest.raises(InsufficientResourcesError, match="ram_insufficient"):
            await worker.matte_still_governed(
                src_img,
                governor=low_gov,
                requested_model="bria-rmbg-2.0",
            )
        assert infer_calls == 0

        # Cannot spoof higher available_ram_gib past governor's live memory reading
        with pytest.raises(InsufficientResourcesError, match="ram_insufficient"):
            await worker.matte_still_governed(
                src_img,
                governor=low_gov,
                requested_model="rmbg-2.0",
                available_ram_gib=6.0,
            )
        assert infer_calls == 0

        # Healthy governor (>= 3.5 GiB) admits rmbg-2.0 AND reads image from disk EXACTLY ONCE!
        monkeypatch.setattr(matting_mod, "_detect_available_ram_gib", lambda: 2.0)
        validate_calls = 0
        orig_validate = worker.validate_still_input

        def _counting_validate(
            image_path: Path, *, allowed_root: Path | None = None
        ) -> tuple[Path, bytes]:
            nonlocal validate_calls
            validate_calls += 1
            return orig_validate(image_path, allowed_root=allowed_root)

        monkeypatch.setattr(worker, "validate_still_input", _counting_validate)
        res = await worker.matte_still_async(
            src_img,
            governor=ok_gov,
            requested_model="bria-rmbg-2.0",
        )
        assert res["ok"] is True
        assert res["model_id"] == "rmbg-2.0"
        assert infer_calls == 1
        assert validate_calls == 1, f"Expected single disk read on cache miss, got {validate_calls}"
    finally:
        low_db.close_all()
        ok_db.close_all()


# ---------------------------------------------------------------------------
# 3. mms_q8_onnx Unlocked Worker (Romanization + CTC Viterbi) & Plugin Route
# ---------------------------------------------------------------------------


def test_mms_aligner_unlocked_worker_ctc_viterbi_and_plugin_route(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Isolate missing-weight fallback assertions from any host-installed MMS weights
    monkeypatch.delenv("PERSIANCRAFT_MMS_MODEL_PATH", raising=False)
    monkeypatch.delenv("PERSIANCRAFT_ALIGNER_MODELS_DIR", raising=False)
    monkeypatch.delenv("PERSIANCRAFT_MODELS_DIR", raising=False)
    # 1. Verify MMS 31-token CTC vocab & deterministic Persian romanization
    assert len(MMS_CTC_VOCAB) == 31
    assert romanize_persian_for_mms("سلام دنیا") == "slam dnya"

    # 2. Synthetic CTC Viterbi alignment recovers exact Persian word timestamps
    words = ["سلام", "دنیا"]
    rom = ["slam", "dnya"]
    num_frames = 20
    logits = [[-5.0] * 31 for _ in range(num_frames)]
    # Frames 0..1 blank, 2..9 "slam" (2 frames per char), 10..11 blank, 12..19 "dnya"
    for f in (0, 1, 10, 11):
        logits[f][0] = 5.0
    for idx, ch in enumerate("slam"):
        tid = MMS_DEFAULT_VOCAB_MAP[ch]
        logits[2 + idx * 2][tid] = 6.0
        logits[2 + idx * 2 + 1][tid] = 6.0
    for idx, ch in enumerate("dnya"):
        tid = MMS_DEFAULT_VOCAB_MAP[ch]
        logits[12 + idx * 2][tid] = 6.0
        logits[12 + idx * 2 + 1][tid] = 6.0

    aligned = ctc_viterbi_align(logits, words, romanized_words=rom, audio_duration_ms=2000)
    assert [w["word"] for w in aligned] == ["سلام", "دنیا"]
    assert aligned[0]["start_ms"] == 200
    assert aligned[0]["end_ms"] == 1000
    assert aligned[1]["start_ms"] == 1200
    assert aligned[1]["end_ms"] == 2000

    # 3. Full worker run with 16k WAV + fake ONNX runtime enforces arena/pattern=False & JSON
    wav_path = tmp_path / "sample.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<16000h", *([1000, -1000] * 8000)))

    tensor_in, dur_ms = load_audio_mono_16k_f32(wav_path)
    assert dur_ms == 1000
    assert len(tensor_in[0]) == 16000

    fake_model = tmp_path / "model.q8.onnx"
    fake_model.write_bytes(b"FAKE_MMS_Q8")
    out_json = tmp_path / "mms_out.json"
    seen_opts: list[Any] = []

    class _FakeOpts:
        enable_cpu_mem_arena = True
        enable_mem_pattern = True
        intra_op_num_threads = 8
        inter_op_num_threads = 8

    class _FakeSess:
        def __init__(self, _path: str, *, sess_options: Any = None, **_kw: Any) -> None:
            seen_opts.append(sess_options)

        def get_inputs(self) -> list[Any]:
            return [
                types.SimpleNamespace(name="waveform", type="tensor(float)"),
                types.SimpleNamespace(name="attention_mask", type="tensor(int64)"),
            ]

        def run(self, _out: Any, feeds: dict[str, Any]) -> list[Any]:
            assert set(feeds.keys()) == {"waveform", "attention_mask"}
            wf_in = feeds["waveform"]
            mask_in = feeds["attention_mask"]
            assert len(mask_in[0]) == len(wf_in[0])
            assert all(v == 1 for v in mask_in[0])
            return [[logits]]

    fake_ort = types.SimpleNamespace(SessionOptions=_FakeOpts, InferenceSession=_FakeSess)
    res = align_audio_file_mms(
        wav_path,
        "سلام دنیا",
        output_path=out_json,
        model_path=fake_model,
        allowed_root=tmp_path,
        ort_module=fake_ort,
    )
    assert res["ok"] is True
    assert res["onnx_cpu_mem_arena"] is False
    assert seen_opts[0].enable_cpu_mem_arena is False
    assert seen_opts[0].enable_mem_pattern is False
    assert seen_opts[0].intra_op_num_threads <= 2
    assert seen_opts[0].inter_op_num_threads == 1
    assert out_json.is_file()
    persisted = json.loads(out_json.read_text(encoding="utf-8"))
    assert [w["word"] for w in persisted["words"]] == ["سلام", "دنیا"]

    # Path traversal rejected
    with pytest.raises(MmsAlignValidationError, match="traversal"):
        align_audio_file_mms(tmp_path / ".." / "evil.wav", "سلام", model_path=fake_model)

    # CLI exits 3 when model weights are missing
    transcript_txt = tmp_path / "tr.txt"
    transcript_txt.write_text("سلام دنیا", encoding="utf-8")
    rc_missing = mms_align_main(
        [
            "--audio",
            str(wav_path),
            "--transcript",
            str(transcript_txt),
            "--output",
            str(tmp_path / "cli_out.json"),
            "--model",
            str(tmp_path / "absent.onnx"),
        ]
    )
    assert rc_missing == 3

    # 4. MmsOnnxQ8Aligner is unlocked by default (no PermissionError!):
    #    - Missing weights on real WAV returns labeled fallback (:drift_fallback).
    #    - Installed weights + WAV invoke the MMS subprocess worker and return its timestamps.
    mms = MmsOnnxQ8Aligner()
    assert mms.manifest.enabled is True
    assert mms.healthcheck()["worker_available"] is True
    tl_fallback = mms.align(wav_path, "سلام دنیا")
    assert tl_fallback.source_aligner == "mms_q8_onnx:drift_fallback"
    assert len(tl_fallback.words) == 2

    worker_calls = 0

    def _fake_align_runner(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        nonlocal worker_calls
        worker_calls += 1
        out_p = Path(cmd[cmd.index("--output") + 1])
        payload = {
            "ok": True,
            "source_aligner": "mms_q8_onnx",
            "total_duration_ms": 1000,
            "words": [
                {"word": "سلام", "start_ms": 150, "end_ms": 480},
                {"word": "دنیا", "start_ms": 540, "end_ms": 960},
            ],
        }
        out_p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=json.dumps(payload), stderr=""
        )

    mms_wired = MmsOnnxQ8Aligner(model_path=fake_model, subprocess_runner=_fake_align_runner)
    tl_worker = mms_wired.align(wav_path, "سلام دنیا")
    assert worker_calls == 1
    assert tl_worker.source_aligner == "mms_q8_onnx"
    assert [(w.word, w.start_ms, w.end_ms) for w in tl_worker.words] == [
        ("سلام", 150, 480),
        ("دنیا", 540, 960),
    ]

    container = build_container(
        _make_test_settings(tmp_path / "c_default", unrestricted_licenses=True)
    )
    try:
        reg_mms = container.registry.get("mms_q8_onnx")
        assert isinstance(reg_mms, MmsOnnxQ8Aligner)
        assert reg_mms.manifest.enabled is True
        tl_container = reg_mms.align(wav_path, "سلام دنیا")
        assert tl_container.source_aligner == "mms_q8_onnx:drift_fallback"
    finally:
        container.db.close_all()

    # Default unrestricted_licenses=True allows enabling mms_q8_onnx with zero license block (200)
    app_unrestricted = create_app(
        _make_test_settings(tmp_path / "api_unrestricted", unrestricted_licenses=True)
    )
    with TestClient(app_unrestricted) as client:
        r_enable = client.patch("/api/v1/plugins/mms_q8_onnx", json={"enabled": True})
        assert r_enable.status_code == 200
        assert r_enable.json()["plugin"]["enabled"] is True

        r_disable = client.patch("/api/v1/plugins/mms_q8_onnx", json={"enabled": False})
        assert r_disable.status_code == 200
        assert r_disable.json()["plugin"]["enabled"] is False

    # Explicit restrictive opt-in (unrestricted_licenses=False) blocks enabling non-commercial
    # mms_q8_onnx without allow_non_commercial=True (403), and allows explicit opt-in (200).
    app_restrictive = create_app(
        _make_test_settings(tmp_path / "api_restrictive", unrestricted_licenses=False)
    )
    with TestClient(app_restrictive) as client:
        r_denied = client.patch("/api/v1/plugins/mms_q8_onnx", json={"enabled": True})
        assert r_denied.status_code == 403

        r_opt_in = client.patch(
            "/api/v1/plugins/mms_q8_onnx",
            json={"enabled": True, "allow_non_commercial": True},
        )
        assert r_opt_in.status_code == 200
        assert r_opt_in.json()["plugin"]["enabled"] is True

        r_disable = client.patch("/api/v1/plugins/mms_q8_onnx", json={"enabled": False})
        assert r_disable.status_code == 200
        assert r_disable.json()["plugin"]["enabled"] is False


# ---------------------------------------------------------------------------
# 4. Linter R19_CONTINUITY_BIBLE & R20_SCENE_VARIETY_PACING
# ---------------------------------------------------------------------------


def test_linter_r19_continuity_bible_missing_assets_and_comic_speaker_drift() -> None:
    spec_bad = _make_project(
        beats=[
            BeatSpec(
                id="scene_cutout",
                index=0,
                is_hook=True,
                display_text="شروع داستان",
                tts_text="شروع داستان",
                target_duration_ms=2500,
                scene_type="depth_cutout",
                scene_props={"image_asset_id": "missing_portrait.png"},
            ),
            BeatSpec(
                id="scene_product",
                index=1,
                display_text="معرفی محصول",
                tts_text="معرفی محصول",
                target_duration_ms=2500,
                scene_type="product_showcase",
                scene_props={"media_asset_id": "   "},
            ),
            BeatSpec(
                id="scene_comic_1",
                index=2,
                display_text="صحنه اول کمیک",
                tts_text="صحنه اول کمیک",
                target_duration_ms=2500,
                scene_type="comic_drama",
                scene_props={"image_asset_id": "panel_ok.png", "speaker": "علی"},
            ),
            BeatSpec(
                id="scene_comic_2",
                index=3,
                display_text="صحنه دوم کمیک",
                tts_text="صحنه دوم کمیک",
                target_duration_ms=2500,
                scene_type="comic_drama",
                scene_props={
                    "asset_id": "panel_ok.png",
                    "panels": [
                        {"speaker": "علي", "caption": "سلام"},
                        {"speaker": "   ", "caption": "خداحافظ"},
                    ],
                },
            ),
            BeatSpec(
                id="scene_comic_3",
                index=4,
                display_text="صحنه سوم کمیک",
                tts_text="صحنه سوم کمیک",
                target_duration_ms=2500,
                scene_type="comic_drama",
                scene_props={"speaker": " مریم "},
            ),
            BeatSpec(
                id="scene_showcase",
                index=5,
                display_text="نمایش محصول بدون دارایی",
                tts_text="نمایش محصول بدون دارایی",
                target_duration_ms=2500,
                scene_type="product_showcase",
                scene_props={"asset_id": "undeclared_showcase.png"},
            ),
        ],
        extensions={"assets": ["panel_ok.png"]},
    )

    report = ProjectLinter().lint(spec_bad)
    assert report.passed is True  # WARNING-only, never blocks valid spec as ERROR
    r19 = [i for i in report.issues if i.rule_id == "R19_CONTINUITY_BIBLE"]
    assert all(i.severity == "WARN" for i in r19)
    assert len(r19) >= 5
    combined_msgs = "\n".join(f"{i.beat_id}:{i.message}" for i in r19)
    assert "scene_cutout" in combined_msgs
    assert "missing_portrait.png" in combined_msgs
    assert "scene_product" in combined_msgs
    assert "scene_comic_1" in combined_msgs
    assert "scene_comic_2" in combined_msgs
    assert "scene_comic_3" in combined_msgs
    assert "scene_showcase" in combined_msgs
    assert "undeclared_showcase.png" in combined_msgs


def test_linter_r19_detects_actual_renderer_asset_prop_keys() -> None:
    spec_renderer_props = _make_project(
        beats=[
            BeatSpec(
                id="ps_missing",
                index=0,
                is_hook=True,
                display_text="معرفی محصول",
                tts_text="معرفی محصول",
                target_duration_ms=2500,
                scene_type="product_showcase",
                scene_props={"product_url": "/assets/missing.png"},
            ),
            BeatSpec(
                id="dc_missing",
                index=1,
                display_text="برش عمقی",
                tts_text="برش عمقی",
                target_duration_ms=2500,
                scene_type="depth_cutout",
                scene_props={
                    "cutout_url": "/assets/missing_cutout.png",
                    "background_url": "/assets/missing_bg.png",
                },
            ),
            BeatSpec(
                id="cd_missing_panel",
                index=2,
                display_text="پنل کمیک",
                tts_text="پنل کمیک",
                target_duration_ms=2500,
                scene_type="comic_drama",
                scene_props={
                    "panels": [
                        {"image_url": "/assets/missing_panel.png", "speaker": "علی"},
                    ]
                },
            ),
            BeatSpec(
                id="ps_known",
                index=3,
                display_text="محصول معتبر",
                tts_text="محصول معتبر",
                target_duration_ms=2500,
                scene_type="product_showcase",
                scene_props={"product_url": "/assets/known.png"},
            ),
        ],
        extensions={"assets": ["known.png"]},
    )

    report = ProjectLinter().lint(spec_renderer_props)
    assert report.passed is True
    r19 = [i for i in report.issues if i.rule_id == "R19_CONTINUITY_BIBLE"]
    assert len(r19) == 4
    by_beat = [(i.beat_id, i.message) for i in r19]
    assert any(b == "ps_missing" and "/assets/missing.png" in m for b, m in by_beat)
    assert any(b == "dc_missing" and "/assets/missing_cutout.png" in m for b, m in by_beat)
    assert any(b == "dc_missing" and "/assets/missing_bg.png" in m for b, m in by_beat)
    assert any(b == "cd_missing_panel" and "/assets/missing_panel.png" in m for b, m in by_beat)
    assert not any(b == "ps_known" for b, _ in by_beat)


def test_persian_tone_preset_serializes_register_alias_without_pydantic_211_config() -> None:
    assert "serialize_by_alias" not in PersianTonePreset.model_config
    preset = list_tone_presets()[0]
    dumped = preset.model_dump()
    assert dumped["register"] == preset.register
    assert "tone_register" not in dumped

    dumped_json = json.loads(preset.model_dump_json())
    assert dumped_json["register"] == preset.register
    assert "tone_register" not in dumped_json

    rebuilt = PersianTonePreset.model_validate(dumped)
    assert rebuilt.register == preset.register
    assert rebuilt.model_dump(by_alias=False)["tone_register"] == preset.register


def test_linter_r20_scene_variety_pacing_and_clean_varied_project_has_zero_r19_r20() -> None:
    # Monotonous: 4 scenes all using blueprint_puppet
    monotonous_beats = [
        BeatSpec(
            id=f"mono_{idx}",
            index=idx,
            is_hook=(idx == 0),
            display_text="متن کوتاه تستی",
            tts_text="متن کوتاه تستی",
            target_duration_ms=2500,
            scene_type="blueprint_puppet",
        )
        for idx in range(4)
    ]
    mono_report = ProjectLinter().lint(_make_project(monotonous_beats))
    r20_mono = [i for i in mono_report.issues if i.rule_id == "R20_SCENE_VARIETY_PACING"]
    assert len(r20_mono) == 1
    assert r20_mono[0].severity == "WARN"
    assert "blueprint_puppet" in r20_mono[0].message

    # Over-long single scene (> 12.0s) in 9:16 vertical short
    long_scene_spec = _make_project(
        beats=[
            BeatSpec(
                id="hook_ok",
                index=0,
                is_hook=True,
                display_text="شروع سریع",
                tts_text="شروع سریع",
                target_duration_ms=2000,
                scene_type="kinetic_typo",
            ),
            BeatSpec(
                id="scene_stagnant",
                index=1,
                display_text="صحنه خیلی طولانی",
                tts_text="صحنه خیلی طولانی",
                target_duration_ms=13_500,
                scene_type="photo_kenburns",
            ),
        ],
        aspect_ratio="9:16",
        format_profile="shorts",
    )
    long_report = ProjectLinter().lint(long_scene_spec)
    r20_long = [i for i in long_report.issues if i.rule_id == "R20_SCENE_VARIETY_PACING"]
    assert len(r20_long) == 1
    assert r20_long[0].severity == "WARN"
    assert r20_long[0].beat_id == "scene_stagnant"

    # Clean varied project with declared assets & consistent comic speakers -> ZERO R19 / R20!
    clean_varied_spec = _make_project(
        beats=[
            BeatSpec(
                id="v1",
                index=0,
                is_hook=True,
                display_text="تیتر کوتاه شروع",
                tts_text="تیتر کوتاه شروع",
                target_duration_ms=2500,
                scene_type="kinetic_typo",
            ),
            BeatSpec(
                id="v2",
                index=1,
                display_text="معرفی شخصیت",
                tts_text="معرفی شخصیت",
                target_duration_ms=3000,
                scene_type="depth_cutout",
                scene_props={"image_asset_id": "hero_cutout.png"},
            ),
            BeatSpec(
                id="v3",
                index=2,
                display_text="گفتگوی اول",
                tts_text="گفتگوی اول",
                target_duration_ms=3000,
                scene_type="comic_drama",
                scene_props={"image_asset_id": "panel_1.png", "speaker": "علی"},
            ),
            BeatSpec(
                id="v4",
                index=3,
                display_text="گفتگوی دوم",
                tts_text="گفتگوی دوم",
                target_duration_ms=3000,
                scene_type="comic_drama",
                scene_props={"image_asset_id": "panel_2.png", "speaker": "علی"},
            ),
        ],
        extensions={"assets": ["hero_cutout.png", "panel_1.png", "panel_2.png"]},
    )
    clean_report = ProjectLinter().lint(clean_varied_spec)
    assert clean_report.passed is True
    assert not any(
        i.rule_id in {"R19_CONTINUITY_BIBLE", "R20_SCENE_VARIETY_PACING"}
        for i in clean_report.issues
    )


def test_linter_hard_rejects_eleven_flash_v2_5_for_persian_even_with_custom_rules() -> None:
    for bad_model in ("eleven_flash_v2_5", "ELEVEN_FLASH_V2_5", " eleven_flash_v2_5 "):
        spec = _make_project(
            beats=[
                BeatSpec(
                    id="b0",
                    index=0,
                    is_hook=True,
                    display_text="سلام دنیا",
                    tts_text="سلام دنیا",
                    target_duration_ms=2000,
                )
            ]
        ).model_copy(
            update={
                "audio_config": AudioConfigSpec(
                    voice_provider="elevenlabs_rest",
                    voice_id="custom_fa_clone_01",
                    model_id=bad_model,
                )
            }
        )
        # Even custom rules overriding unsupported_persian_models cannot allow eleven_flash_v2_5!
        report = ProjectLinter(rules={"unsupported_persian_models": []}).lint(spec)
        assert report.passed is False
        assert any(
            i.rule_id == "R14_PERSIAN_MODEL_SUPPORT" and i.severity == "ERROR"
            for i in report.issues
        )


def test_mms_aligner_b4_sys_executable_env_separate_roots_and_flac_decode(
    tmp_path: Path,
) -> None:
    audio_dir = tmp_path / "audio_cas"
    out_dir = tmp_path / "run_out"
    model_dir = tmp_path / "models"
    for d in (audio_dir, out_dir, model_dir):
        d.mkdir(parents=True)

    wav_path = audio_dir / "voice.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<16000h", *([1200, -1200] * 8000)))

    fake_model = model_dir / "model.q8.onnx"
    fake_model.write_bytes(b"FAKE_MMS_Q8")

    # 1. build_subprocess_cmd uses sys.executable (never hardcoded "python3") and separate roots
    mms = MmsOnnxQ8Aligner()
    cmd = mms.build_subprocess_cmd(
        wav_path,
        out_dir / "tr.txt",
        out_dir / "out.json",
        model_path=fake_model,
        allowed_input_root=audio_dir,
        allowed_output_root=out_dir,
        allowed_model_root=model_dir,
    )
    assert cmd[0] == sys.executable
    assert "--allowed-input-root" in cmd and str(audio_dir) in cmd
    assert "--allowed-output-root" in cmd and str(out_dir) in cmd
    assert "--allowed-model-root" in cmd and str(model_dir) in cmd

    # 2. run_subprocess_align passes ORT memory-safe env vars & separate roots to runner
    captured: dict[str, Any] = {}

    def _fake_runner(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["argv"] = list(argv)
        captured["kwargs"] = dict(kwargs)
        out_idx = argv.index("--output") + 1
        Path(argv[out_idx]).write_text(
            json.dumps(
                {
                    "ok": True,
                    "total_duration_ms": 1000,
                    "words": [
                        {"word": "سلام", "start_ms": 0, "end_ms": 500},
                        {"word": "دنیا", "start_ms": 500, "end_ms": 1000},
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(args=argv, returncode=0, stdout="{}", stderr="")

    tl = mms.run_subprocess_align(
        wav_path,
        "سلام دنیا",
        model_path=fake_model,
        allowed_input_root=audio_dir,
        allowed_model_root=model_dir,
        runner=_fake_runner,
    )
    assert [w.display_word for w in tl.words] == ["سلام", "دنیا"]
    assert captured["argv"][0] == sys.executable
    assert "--allowed-input-root" in captured["argv"]
    assert "--allowed-output-root" in captured["argv"]
    assert "--allowed-model-root" in captured["argv"]
    sub_env = captured["kwargs"]["env"]
    assert sub_env["OMP_NUM_THREADS"] == "2"
    assert sub_env["OPENBLAS_NUM_THREADS"] == "1"
    assert sub_env["MKL_NUM_THREADS"] == "1"
    assert sub_env["PERSIANCRAFT_ONNX_DISABLE_MEM_ARENA"] == "1"

    # 3. Separate allowed_input_root / allowed_output_root / allowed_model_root in worker & CLI
    logits = [[-5.0] * 31 for _ in range(12)]
    for idx, ch in enumerate("slam"):
        logits[idx][MMS_DEFAULT_VOCAB_MAP[ch]] = 6.0
    for idx, ch in enumerate("dnya"):
        logits[6 + idx][MMS_DEFAULT_VOCAB_MAP[ch]] = 6.0

    class _FakeOpts:
        enable_cpu_mem_arena = True
        enable_mem_pattern = True
        intra_op_num_threads = 4
        inter_op_num_threads = 4

    class _FakeSess:
        def __init__(self, _path: str, **_kw: Any) -> None:
            pass

        def get_inputs(self) -> list[Any]:
            return [types.SimpleNamespace(name="input_values")]

        def run(self, _out: Any, _feeds: dict[str, Any]) -> list[Any]:
            return [[logits]]

    fake_ort = types.SimpleNamespace(SessionOptions=_FakeOpts, InferenceSession=_FakeSess)
    sep_out = out_dir / "sep_aligned.json"
    res = align_audio_file_mms(
        wav_path,
        "سلام دنیا",
        output_path=sep_out,
        model_path=fake_model,
        allowed_input_root=audio_dir,
        allowed_output_root=out_dir,
        allowed_model_root=model_dir,
        ort_module=fake_ort,
    )
    assert res["ok"] is True
    assert sep_out.is_file()

    # Escaping any individual root fails closed
    with pytest.raises(MmsAlignValidationError, match="escapes"):
        align_audio_file_mms(
            wav_path,
            "سلام دنیا",
            output_path=sep_out,
            model_path=fake_model,
            allowed_input_root=model_dir,
            allowed_output_root=out_dir,
            allowed_model_root=model_dir,
            ort_module=fake_ort,
        )
    with pytest.raises(MmsAlignValidationError, match="escapes"):
        align_audio_file_mms(
            wav_path,
            "سلام دنیا",
            output_path=sep_out,
            model_path=fake_model,
            allowed_input_root=audio_dir,
            allowed_output_root=audio_dir,
            allowed_model_root=model_dir,
            ort_module=fake_ort,
        )
    with pytest.raises(MmsAlignValidationError, match="escapes"):
        align_audio_file_mms(
            wav_path,
            "سلام دنیا",
            output_path=sep_out,
            model_path=fake_model,
            allowed_input_root=audio_dir,
            allowed_output_root=out_dir,
            allowed_model_root=audio_dir,
            ort_module=fake_ort,
        )

    # CLI rejects escaped root with exit code 2
    tr_file = out_dir / "tr.txt"
    tr_file.write_text("سلام دنیا", encoding="utf-8")
    rc_escape = mms_align_main(
        [
            "--audio",
            str(wav_path),
            "--transcript",
            str(tr_file),
            "--output",
            str(out_dir / "cli_sep.json"),
            "--model",
            str(fake_model),
            "--allowed-input-root",
            str(model_dir),
            "--allowed-output-root",
            str(out_dir),
            "--allowed-model-root",
            str(model_dir),
        ]
    )
    assert rc_escape == 2

    # 4. Real FLAC decode via hardened FFmpeg fallback + duration cap
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        flac_path = audio_dir / "voice.flac"
        enc = subprocess.run(  # noqa: S603
            [ffmpeg_bin, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
             "-i", str(wav_path), str(flac_path)],
            capture_output=True,
            check=False,
            timeout=30,
        )
        assert enc.returncode == 0, enc.stderr
        tensor_flac, flac_dur_ms = load_audio_mono_16k_f32(flac_path)
        assert 950 <= flac_dur_ms <= 1050
        assert 15500 <= len(tensor_flac[0]) <= 16500

        with pytest.raises(MmsAlignValidationError, match="duration|max"):
            load_audio_mono_16k_f32(flac_path, max_duration_s=0.25)


def test_mms_ctc_viterbi_m2_final_frame_nan_and_inf_fallback() -> None:
    words = ["سلام", "دنیا"]
    rom = ["slam", "dnya"]
    num_frames = 20

    def _base_logits() -> list[list[float]]:
        grid = [[-5.0] * 31 for _ in range(num_frames)]
        for f in (0, 1, 10, 11):
            grid[f][0] = 5.0
        for idx, ch in enumerate("slam"):
            tid = MMS_DEFAULT_VOCAB_MAP[ch]
            grid[2 + idx * 2][tid] = 6.0
            grid[2 + idx * 2 + 1][tid] = 6.0
        for idx, ch in enumerate("dnya"):
            tid = MMS_DEFAULT_VOCAB_MAP[ch]
            grid[12 + idx * 2][tid] = 6.0
            grid[12 + idx * 2 + 1][tid] = 6.0
        return grid

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        # Inject non-finite value into the FINAL frame (including unused vocab column)
        final_bad = _base_logits()
        final_bad[-1][30] = bad_val
        aligned_final = ctc_viterbi_align(
            final_bad, words, romanized_words=rom, audio_duration_ms=2000
        )
        assert aligned_final == [
            {"word": "سلام", "start_ms": 0, "end_ms": 1000},
            {"word": "دنیا", "start_ms": 1000, "end_ms": 2000},
        ], f"Final-frame {bad_val!r} failed to trigger clean proportional fallback: {aligned_final}"

        # Also verify middle-frame non-finite value triggers clean proportional fallback
        mid_bad = _base_logits()
        mid_bad[5][1] = bad_val
        aligned_mid = ctc_viterbi_align(
            mid_bad, words, romanized_words=rom, audio_duration_ms=2000
        )
        assert aligned_mid == [
            {"word": "سلام", "start_ms": 0, "end_ms": 1000},
            {"word": "دنیا", "start_ms": 1000, "end_ms": 2000},
        ]


def test_pr46_matting_default_6gb_and_explicit_restrictive_mode() -> None:
    # #15: Named default_6gb_model is honored (not overridden by rmbg-2.0 at 4.0 GiB),
    # while "auto" uses RAM-ranked selection and explicit rmbg-2.0 remains selectable.
    provider = CommercialMattingProvider()
    provider.manifest.config["default_6gb_model"] = "birefnet-general-lite"
    assert provider.select_model("6gb_studio", available_ram_gib=4.0)["model_id"] == (
        "birefnet-general-lite"
    )
    with pytest.raises(ValueError, match="ram_insufficient"):
        provider.select_model("6gb_studio", available_ram_gib=2.0)
    assert (
        provider.select_model(
            "6gb_studio", requested_model="rmbg-2.0", available_ram_gib=4.0
        )["model_id"]
        == "rmbg-2.0"
    )

    provider.manifest.config["default_6gb_model"] = "ben2"
    assert provider.select_model("6gb_studio", available_ram_gib=4.0)["model_id"] == "ben2"

    provider.manifest.config["default_6gb_model"] = "auto"
    assert provider.select_model("6gb_studio", available_ram_gib=4.0)["model_id"] == "rmbg-2.0"
    assert provider.select_model("6gb_studio", available_ram_gib=3.0)["model_id"] == (
        "birefnet-general-lite"
    )
    assert provider.select_model("6gb_studio", available_ram_gib=2.0)["model_id"] == "modnet"

    # Arch Minor #2: explicit allow_unrestricted_licenses=False enforces commercial-only mode
    restrictive = CommercialMattingProvider(allow_unrestricted_licenses=False)
    assert "rmbg-2.0" in restrictive.healthcheck()["blocked_models"]
    assert restrictive.select_model("6gb_studio", available_ram_gib=4.0)["model_id"] == (
        "birefnet-general-lite"
    )
    with pytest.raises(ValueError, match="non-commercial"):
        restrictive.select_model(
            "6gb_studio", requested_model="rmbg-2.0", available_ram_gib=4.0
        )
    assert (
        restrictive.select_model(
            "6gb_studio",
            requested_model="rmbg-2.0",
            allow_unrestricted_licenses=True,
            available_ram_gib=4.0,
        )["model_id"]
        == "rmbg-2.0"
    )


def test_pr46_mms_vocab_memory_budget_romanizer_retry_scratch_dir_and_whisper_offline(
    tmp_path: Path,
) -> None:
    from persiancraft.providers.aligner.adapters import FasterWhisperStableTsAligner
    from persiancraft.workers.mms_align import load_mms_vocab, romanize_words_for_mms

    # #20: Built-in MMS vocab matches published romara-labs/mms-300m-1130-forced-aligner-ONNX
    assert MMS_DEFAULT_VOCAB_MAP["<blank>"] == 0
    assert MMS_DEFAULT_VOCAB_MAP["<pad>"] == 1
    assert MMS_DEFAULT_VOCAB_MAP["</s>"] == 2
    assert MMS_DEFAULT_VOCAB_MAP["<unk>"] == 3
    assert MMS_DEFAULT_VOCAB_MAP["a"] == 4
    assert MMS_DEFAULT_VOCAB_MAP["i"] == 5
    assert MMS_DEFAULT_VOCAB_MAP["b"] == 20
    assert MMS_DEFAULT_VOCAB_MAP["'"] == 28
    assert MMS_DEFAULT_VOCAB_MAP["x"] == 30

    # Sibling vocab.json overrides built-in map; corrupt vocab.json fails closed
    model_dir = tmp_path / "mms_vocab"
    model_dir.mkdir()
    model_file = model_dir / "model.q8.onnx"
    model_file.write_bytes(b"FAKE")
    custom_vocab = {"<blank>": 0, "a": 1, "b": 2, "<unk>": 3}
    (model_dir / "vocab.json").write_text(json.dumps(custom_vocab), encoding="utf-8")
    loaded_vocab, loaded_blank = load_mms_vocab(model_file)
    assert loaded_vocab == custom_vocab
    assert loaded_blank == 0
    (model_dir / "vocab.json").write_text("{bad json", encoding="utf-8")
    with pytest.raises(MmsAlignValidationError, match="vocab.json"):
        load_mms_vocab(model_file)

    # #19: CTC alignment enforces frame*state memory budget BEFORE allocation
    small_logits = [[0.0] * 31 for _ in range(20)]
    with pytest.raises(MmsAlignValidationError, match="memory budget"):
        ctc_viterbi_align(
            small_logits,
            ["سلام", "دنیا"],
            romanized_words=["slam", "dnya"],
            audio_duration_ms=2000,
            max_dp_cells=100,
        )

    # #42: Positional-only romanizer raising ValueError on retry still falls back cleanly,
    #      while a working positional-only romanizer succeeds.
    class _FailingPosOnlyUroman:
        def romanize_string(self, text: str) -> str:
            raise ValueError(f"unsupported spelling: {text}")

    class _WorkingPosOnlyUroman:
        def romanize_string(self, text: str) -> str:
            return "salam" if text == "سلام" else "donya"

    assert romanize_words_for_mms(
        ["سلام", "دنیا"],
        uroman_module=types.SimpleNamespace(Uroman=_FailingPosOnlyUroman),
    ) == ["slam", "dnya"]
    assert romanize_words_for_mms(
        ["سلام", "دنیا"],
        uroman_module=types.SimpleNamespace(Uroman=_WorkingPosOnlyUroman),
    ) == ["salam", "donya"]

    # #37: MmsOnnxQ8Aligner.run_subprocess_align creates scratch dir INSIDE allowed_output_root
    audio_dir = tmp_path / "sep_audio"
    out_root = tmp_path / "sep_out"
    audio_dir.mkdir()
    wav_file = audio_dir / "clip.wav"
    with wave.open(str(wav_file), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<1600h", *([0] * 1600)))

    seen_scratch: dict[str, Path] = {}

    def _check_scratch_runner(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        tr_p = Path(cmd[cmd.index("--transcript") + 1]).resolve()
        out_p = Path(cmd[cmd.index("--output") + 1]).resolve()
        seen_scratch["transcript"] = tr_p
        seen_scratch["output"] = out_p
        assert tr_p.is_relative_to(out_root.resolve())
        assert out_p.is_relative_to(out_root.resolve())
        payload = {
            "ok": True,
            "total_duration_ms": 100,
            "words": [{"word": "سلام", "start_ms": 10, "end_ms": 90}],
        }
        out_p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=json.dumps(payload), stderr=""
        )

    mms = MmsOnnxQ8Aligner()
    tl_sep = mms.run_subprocess_align(
        wav_file,
        "سلام",
        model_path=model_file,
        allowed_input_root=audio_dir,
        allowed_output_root=out_root,
        allowed_model_root=model_dir,
        runner=_check_scratch_runner,
    )
    assert tl_sep.words[0].start_ms == 10
    assert seen_scratch["transcript"].is_relative_to(out_root.resolve())

    # #36: FasterWhisperStableTsAligner.transcribe_words enforces offline local bundle
    fw = FasterWhisperStableTsAligner()
    incomplete_dir = tmp_path / "whisper_missing_tok"
    incomplete_dir.mkdir()
    (incomplete_dir / "model.bin").write_bytes(b"BIN")
    fake_fw_calls: list[tuple[str, dict[str, Any]]] = []

    class _OfflineWhisper:
        def __init__(self, path: str, **kwargs: Any) -> None:
            fake_fw_calls.append((path, kwargs))

        def transcribe(self, _audio: str, **_kw: Any) -> tuple[list[Any], Any]:
            return (
                [{"words": [{"word": "سلام", "start": 0.1, "end": 0.4}]}],
                types.SimpleNamespace(duration=0.5),
            )

    fake_fw = types.SimpleNamespace(WhisperModel=_OfflineWhisper)
    with pytest.raises(RuntimeError, match="tokenizer.json"):
        fw.transcribe_words(
            wav_file,
            model_size_or_path=str(incomplete_dir),
            whisper_module=fake_fw,
            local_files_only=True,
        )
    (incomplete_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    ok_res = fw.transcribe_words(
        wav_file,
        model_size_or_path=str(incomplete_dir),
        whisper_module=fake_fw,
        local_files_only=True,
    )
    assert fake_fw_calls[-1] == (
        str(incomplete_dir),
        {"device": "cpu", "compute_type": "int8", "cpu_threads": 2, "local_files_only": True},
    )
    assert ok_res["words"] == [{"word": "سلام", "start_ms": 100, "end_ms": 400}]


def test_pr46_r2_restrictive_mms_enforcement_vocab_validation_dp_fallback_and_aligner_fixes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #46 R2: #1/Arch #3 restrictive MMS, #12 vocab validation, DP fallback, aligner fixes."""
    from persiancraft.core.plugins import PluginKind
    from persiancraft.providers.aligner.adapters import FasterWhisperStableTsAligner
    from persiancraft.workers.mms_align import load_mms_vocab

    monkeypatch.delenv("PERSIANCRAFT_MMS_MODEL_PATH", raising=False)
    monkeypatch.delenv("PERSIANCRAFT_ALIGNER_MODELS_DIR", raising=False)
    monkeypatch.delenv("PERSIANCRAFT_MODELS_DIR", raising=False)

    wav_file = tmp_path / "r2_sample.wav"
    with wave.open(str(wav_file), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<16000h", *([800, -800] * 8000)))

    fake_model = tmp_path / "mms_r2" / "model.q8.onnx"
    fake_model.parent.mkdir(parents=True, exist_ok=True)
    fake_model.write_bytes(b"FAKE_MMS_Q8_R2")

    # 1. #1 + Arch #3: Restrictive startup disables mms_q8_onnx & blocks execution until opt-in.
    c_restrictive = build_container(
        _make_test_settings(tmp_path / "c_restrict", unrestricted_licenses=False)
    )
    try:
        reg_mms = c_restrictive.registry.get("mms_q8_onnx")
        assert isinstance(reg_mms, MmsOnnxQ8Aligner)
        assert reg_mms.manifest.enabled is False
        assert reg_mms.allow_unrestricted_licenses is False
        assert c_restrictive.registry.resolve(PluginKind.ALIGNER).manifest.id != "mms_q8_onnx"

        with pytest.raises(PermissionError, match="unrestricted_licenses=False"):
            reg_mms.align(wav_file, "سلام دنیا")
        with pytest.raises(PermissionError, match="unrestricted_licenses=False"):
            reg_mms.run_subprocess_align(wav_file, "سلام دنیا", model_path=fake_model)

        # Explicit per-call opt-in succeeds even under restrictive instance
        tl_opt_in = reg_mms.align(wav_file, "سلام دنیا", allow_non_commercial=True)
        assert tl_opt_in.source_aligner == "mms_q8_onnx:drift_fallback"
        assert len(tl_opt_in.words) == 2
    finally:
        c_restrictive.db.close_all()

    # Explicit per-call deny overrides even a default unrestricted aligner instance
    default_mms = MmsOnnxQ8Aligner()
    assert default_mms.allow_unrestricted_licenses is True
    with pytest.raises(PermissionError, match="non-commercial"):
        default_mms.align(wav_file, "سلام دنیا", allow_non_commercial=False)

    # PATCH API: license is immutable (422), enable requires opt-in (403 -> 200) and syncs runtime
    app_r2 = create_app(_make_test_settings(tmp_path / "api_r2", unrestricted_licenses=False))
    with TestClient(app_r2) as client:
        r_spoof = client.patch(
            "/api/v1/plugins/mms_q8_onnx",
            json={"config_patch": {"license": "MIT"}},
        )
        assert r_spoof.status_code == 422

        r_deny = client.patch("/api/v1/plugins/mms_q8_onnx", json={"enabled": True})
        assert r_deny.status_code == 403
        live_mms = app_r2.state.container.registry.get("mms_q8_onnx")
        with pytest.raises(PermissionError):
            live_mms.align(wav_file, "سلام دنیا")

        r_allow = client.patch(
            "/api/v1/plugins/mms_q8_onnx",
            json={"enabled": True, "allow_non_commercial": True},
        )
        assert r_allow.status_code == 200
        assert live_mms.allow_unrestricted_licenses is True
        assert live_mms.align(wav_file, "سلام دنیا").words

        r_relock = client.patch("/api/v1/plugins/mms_q8_onnx", json={"enabled": False})
        assert r_relock.status_code == 200
        assert live_mms.allow_unrestricted_licenses is False
        with pytest.raises(PermissionError):
            live_mms.align(wav_file, "سلام دنیا")

    # 2. #12: Invalid checkpoint vocab.json schemas fail closed with MmsAlignValidationError
    bad_vocab_cases = [
        "[]",
        "{}",
        json.dumps({"<blank>": -1, "a": 1}),
        json.dumps({"<blank>": True, "a": 1}),
        json.dumps({"<blank>": 0, "a": 0}),
        json.dumps({"a": 0, "b": 1}),
    ]
    vocab_file = fake_model.parent / "vocab.json"
    for raw_bad in bad_vocab_cases:
        vocab_file.write_text(raw_bad, encoding="utf-8")
        with pytest.raises(MmsAlignValidationError):
            load_mms_vocab(fake_model)
    vocab_file.unlink()
    target_outside = tmp_path / "outside_vocab.json"
    target_outside.write_text(json.dumps({"<blank>": 0, "a": 1}), encoding="utf-8")
    vocab_file.symlink_to(target_outside)
    with pytest.raises(MmsAlignValidationError, match="(?i)symlink"):
        load_mms_vocab(fake_model)
    vocab_file.unlink()

    # 3. R2 Minor mms_align.py:736-740: DP budget exceeded keeps measured duration & drift label
    logits = [[-5.0] * 31 for _ in range(20)]

    class _FakeOpts:
        enable_cpu_mem_arena = True
        enable_mem_pattern = True
        intra_op_num_threads = 4
        inter_op_num_threads = 4

    class _FakeSess:
        def __init__(self, _path: str, **_kw: Any) -> None:
            pass

        def get_inputs(self) -> list[Any]:
            return [types.SimpleNamespace(name="input_values", type="tensor(float)")]

        def run(self, _out: Any, _feeds: dict[str, Any]) -> list[Any]:
            return [[logits]]

    fake_ort = types.SimpleNamespace(SessionOptions=_FakeOpts, InferenceSession=_FakeSess)
    dp_res = align_audio_file_mms(
        wav_file,
        "سلام دنیا",
        model_path=fake_model,
        allowed_root=tmp_path,
        ort_module=fake_ort,
        max_dp_cells=100,
    )
    assert dp_res["ok"] is True
    assert dp_res["estimated_fallback"] is True
    assert dp_res["source_aligner"] == "mms_q8_onnx:drift_fallback"
    assert dp_res["fallback_reason"] == "ctc_dp_budget_exceeded"
    assert dp_res["total_duration_ms"] == 1000
    parsed_dp = default_mms.parse_worker_output(dp_res, "سلام دنیا", audio_path=wav_file)
    assert parsed_dp.source_aligner == "mms_q8_onnx:drift_fallback"
    assert parsed_dp.total_duration_ms == 1000

    # 4. R2 Minor aligner/adapters.py:1157: empty raw_alignment {"words": []} still invokes worker
    empty_raw_calls = 0

    def _empty_raw_runner(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        nonlocal empty_raw_calls
        empty_raw_calls += 1
        out_p = Path(cmd[cmd.index("--output") + 1])
        payload = {
            "ok": True,
            "source_aligner": "mms_q8_onnx",
            "total_duration_ms": 1000,
            "words": [
                {"word": "سلام", "start_ms": 120, "end_ms": 450},
                {"word": "دنیا", "start_ms": 500, "end_ms": 920},
            ],
        }
        out_p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=json.dumps(payload), stderr=""
        )

    mms_empty_raw = MmsOnnxQ8Aligner(model_path=fake_model, subprocess_runner=_empty_raw_runner)
    tl_empty_raw = mms_empty_raw.align(wav_file, "سلام دنیا", raw_alignment={"words": []})
    assert empty_raw_calls == 1
    assert tl_empty_raw.source_aligner == "mms_q8_onnx"
    assert [(w.start_ms, w.end_ms) for w in tl_empty_raw.words] == [(120, 450), (500, 920)]

    # 5. R2 Minor aligner/adapters.py:658: constructor model_path used when omitted in transcribe
    whisper_dir = tmp_path / "whisper_ctor_bundle"
    whisper_dir.mkdir()
    (whisper_dir / "model.bin").write_bytes(b"BIN")
    (whisper_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    override_dir = tmp_path / "whisper_override_bundle"
    override_dir.mkdir()
    (override_dir / "model.bin").write_bytes(b"BIN2")
    (override_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    seen_whisper_paths: list[str] = []

    class _RecordingWhisper:
        def __init__(self, path: str, **_kwargs: Any) -> None:
            seen_whisper_paths.append(path)

        def transcribe(self, _audio: str, **_kw: Any) -> tuple[list[Any], Any]:
            return (
                [{"words": [{"word": "سلام", "start": 0.1, "end": 0.5}]}],
                types.SimpleNamespace(duration=1.0),
            )

    fw_ctor = FasterWhisperStableTsAligner(model_path=whisper_dir)
    fw_ctor.transcribe_words(
        wav_file,
        whisper_module=types.SimpleNamespace(WhisperModel=_RecordingWhisper),
        local_files_only=True,
    )
    assert seen_whisper_paths[-1] == str(whisper_dir)
    fw_ctor.transcribe_words(
        wav_file,
        model_size_or_path=str(override_dir),
        whisper_module=types.SimpleNamespace(WhisperModel=_RecordingWhisper),
        local_files_only=True,
    )
    assert seen_whisper_paths[-1] == str(override_dir)
