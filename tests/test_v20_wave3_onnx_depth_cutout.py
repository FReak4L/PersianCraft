"""PersianCraft v2.0 Wave 3 (Worker W3B) tests:
Still-Only CPU ONNX Subject Matting Worker (`persiancraft/workers/onnx_matting.py`)
and 3-Layer Depth Cutout Scene Plugin (`renderer/scenes/depth_cutout.mjs`).
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import threading
import zlib
from pathlib import Path
from typing import Any

import pytest

from persiancraft.core.capsules import REGISTERED_SCENE_TYPES, GenreCapsuleV1
from persiancraft.core.db import Database
from persiancraft.core.governor import (
    InsufficientResourcesError,
    ResourceGovernor,
    ResourceSnapshot,
)
from persiancraft.core.settings import Settings
from persiancraft.workers.onnx_matting import (
    ALLOWED_STILL_EXTS,
    MAX_IMAGE_DIMENSION,
    MAX_INPUT_IMAGE_BYTES,
    MattingRuntimeUnavailableError,
    MattingValidationError,
    StillOnnxMattingWorker,
    _build_preprocess_signature,
    compute_checkpoint_fingerprint,
    compute_matting_cache_key,
    main,
    probe_still_image_dimensions,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RENDERER_DIR = REPO_ROOT / "renderer"
SCENES_DIR = RENDERER_DIR / "scenes"
CDP_PIPE_MJS = RENDERER_DIR / "engine" / "cdp_pipe.mjs"
NODE_BIN = shutil.which("node") or "/usr/bin/node"
OXLINT_BIN = shutil.which("oxlint")


def _make_png_bytes(
    width: int = 8,
    height: int = 8,
    *,
    rgba: tuple[int, int, int, int] = (56, 189, 248, 255),
    header_only: bool = False,
) -> bytes:
    """Create a minimal valid RGBA PNG (or header-only PNG for decompression-bomb tests)."""
    sig = b"\x89PNG\r\n\x1a\n"

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    if header_only:
        return sig + _chunk(b"IHDR", ihdr_data) + _chunk(b"IEND", b"")

    row = b"\x00" + bytes(rgba) * width
    raw = row * height
    idat_data = zlib.compress(raw)
    return sig + _chunk(b"IHDR", ihdr_data) + _chunk(b"IDAT", idat_data) + _chunk(b"IEND", b"")


def _make_jpeg_sof_bytes(width: int, height: int, *, marker: int = 0xC0) -> bytes:
    """Build minimal valid JPEG bytes containing a SOF0/SOF2 marker with (width, height)."""
    components = b"\x01\x11\x00\x02\x11\x00\x03\x11\x00"
    sof_payload = struct.pack(">BHHB", 8, height, width, 3) + components
    seg_len = len(sof_payload) + 2
    return (
        b"\xff\xd8\xff"
        + bytes([marker])
        + struct.pack(">H", seg_len)
        + sof_payload
        + b"\xff\xd9"
    )


def _make_webp_vp8_bytes(width: int, height: int) -> bytes:
    """Build minimal still lossy WebP (VP8 ) header bytes."""
    vp8_payload = (
        b"\x00\x00\x00\x9d\x01\x2a" + struct.pack("<HH", width, height) + b"\x00\x00"
    )
    chunk = b"VP8 " + struct.pack("<I", len(vp8_payload)) + vp8_payload
    return b"RIFF" + struct.pack("<I", 4 + len(chunk)) + b"WEBP" + chunk


def _make_webp_vp8l_bytes(width: int, height: int) -> bytes:
    """Build minimal still lossless WebP (VP8L) header bytes."""
    bits = ((width - 1) & 0x3FFF) | (((height - 1) & 0x3FFF) << 14)
    vp8l_payload = b"\x2f" + struct.pack("<I", bits)
    chunk = b"VP8L" + struct.pack("<I", len(vp8l_payload)) + vp8l_payload
    return b"RIFF" + struct.pack("<I", 4 + len(chunk)) + b"WEBP" + chunk


def _make_webp_vp8x_bytes(width: int, height: int, *, animated: bool = False) -> bytes:
    """Build minimal extended WebP (VP8X) header bytes."""
    flags = 0x02 if animated else 0x10
    w_bytes = (width - 1).to_bytes(3, "little")
    h_bytes = (height - 1).to_bytes(3, "little")
    vp8x_payload = bytes([flags, 0, 0, 0]) + w_bytes + h_bytes
    chunk = b"VP8X" + struct.pack("<I", len(vp8x_payload)) + vp8x_payload
    return b"RIFF" + struct.pack("<I", 4 + len(chunk)) + b"WEBP" + chunk


def _run_node(
    args: list[str],
    *,
    timeout: int = 30,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        [NODE_BIN, *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        shell=False,
        timeout=timeout,
        env=env,
    )


def _run_node_esm_json(
    script: str,
    *,
    timeout: int = 30,
    env: dict[str, str] | None = None,
) -> Any:
    proc = _run_node(["--input-type=module", "-e", script], timeout=timeout, env=env)
    assert proc.returncode == 0, f"Node ESM failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    return json.loads(proc.stdout)


def _discover_live_chrome() -> str | None:
    res = _run_node_esm_json(
        f"""
import fs from "node:fs";
import {{ resolveChromeExecutable }} from {json.dumps(CDP_PIPE_MJS.as_uri())};
const bin = resolveChromeExecutable();
console.log(JSON.stringify({{ bin, exists: fs.existsSync(bin) }}));
"""
    )
    if res["exists"]:
        return str(res["bin"])
    return shutil.which(str(res["bin"]))


def _make_governor(
    tmp_path: Path,
    *,
    free_ram_mib: float = 2048.0,
    free_disk_gib: float = 20.0,
    min_free_ram_mib: int = 512,
    min_free_disk_gib: float = 2.0,
    birefnet_min_free_ram_gib: float = 2.5,
) -> tuple[ResourceGovernor, Database]:
    settings = Settings(
        env="test",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        min_free_ram_mib=min_free_ram_mib,
        min_free_disk_gib=min_free_disk_gib,
        birefnet_min_free_ram_gib=birefnet_min_free_ram_gib,
    )
    db = Database(settings.resolved_db_path())

    def _snapshot(_path: Path) -> ResourceSnapshot:
        return ResourceSnapshot(
            total_ram_mib=4096.0,
            free_ram_mib=free_ram_mib,
            free_ram_gib=round(free_ram_mib / 1024.0, 4),
            total_disk_gib=100.0,
            free_disk_gib=free_disk_gib,
            probed_path=str(tmp_path),
            captured_at="2026-12-12T00:00:00Z",
        )

    return ResourceGovernor(settings, db, snapshot_provider=_snapshot), db


# ---------------------------------------------------------------------------
# 1. Pure-stdlib Still Image Header Dimension Prober
# ---------------------------------------------------------------------------


def test_probe_still_image_dimensions_png_jpeg_webp_and_rejects_video() -> None:
    assert probe_still_image_dimensions(_make_png_bytes(640, 480, header_only=True)) == (640, 480)
    assert probe_still_image_dimensions(_make_jpeg_sof_bytes(1080, 1920, marker=0xC0)) == (
        1080,
        1920,
    )
    assert probe_still_image_dimensions(_make_jpeg_sof_bytes(1280, 720, marker=0xC2)) == (1280, 720)
    assert probe_still_image_dimensions(_make_webp_vp8_bytes(800, 600)) == (800, 600)
    assert probe_still_image_dimensions(_make_webp_vp8l_bytes(512, 768)) == (512, 768)
    assert probe_still_image_dimensions(_make_webp_vp8x_bytes(1024, 1536, animated=False)) == (
        1024,
        1536,
    )

    # Rejects animated WebP, GIF, MP4 ftyp, Matroska, and garbage/truncated headers
    assert probe_still_image_dimensions(_make_webp_vp8x_bytes(512, 512, animated=True)) is None
    assert probe_still_image_dimensions(b"GIF89a\x10\x00\x10\x00\x80\x00\x00") is None
    assert probe_still_image_dimensions(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom") is None
    assert probe_still_image_dimensions(b"\x1a\x45\xdf\xa3" + b"\x00" * 20) is None
    assert probe_still_image_dimensions(b"short") is None


# ---------------------------------------------------------------------------
# 2. StillOnnxMattingWorker License, Profile, Input Validation & CAS Caching
# ---------------------------------------------------------------------------


def test_still_onnx_worker_license_profiles_and_bria_block(tmp_path: Path) -> None:
    src_img = tmp_path / "portrait.png"
    src_img.write_bytes(_make_png_bytes(32, 32))
    out_png = _make_png_bytes(32, 32, rgba=(10, 20, 30, 128))
    seen_infos: list[dict[str, Any]] = []

    def _fake_infer(_raw: bytes, info: dict[str, Any]) -> bytes:
        seen_infos.append(dict(info))
        return out_png

    worker_4gb = StillOnnxMattingWorker(
        cache_dir=tmp_path / "cache",
        runtime_profile="4gb_safe",
        inference_fn=_fake_infer,
    )

    # modnet allowed on 4gb_safe
    res_modnet = worker_4gb.matte_still(src_img)
    assert res_modnet["ok"] is True
    assert res_modnet["cache_hit"] is False
    assert res_modnet["model_id"] == "modnet"
    assert res_modnet["license"] == "Apache-2.0"
    assert res_modnet["onnx_cpu_mem_arena"] is False
    assert seen_infos[-1]["onnx_cpu_mem_arena"] is False
    assert seen_infos[-1]["intra_op_num_threads"] == 2

    # birefnet-general-lite blocked on 4gb_safe without override
    with pytest.raises(MattingValidationError, match="allow_4gb_override"):
        worker_4gb.matte_still(src_img, requested_model="birefnet-general-lite")

    # birefnet-general-lite allowed on 4gb_safe WITH explicit override + >= 2.5 GiB free RAM
    res_override = worker_4gb.matte_still(
        src_img,
        requested_model="birefnet-general-lite",
        allow_4gb_override=True,
        available_ram_gib=3.0,
    )
    assert res_override["model_id"] == "birefnet-general-lite"
    assert res_override["license"] == "MIT"
    assert res_override["cache_key"] != res_modnet["cache_key"]

    # rmbg-2.0 / bria-rmbg-2.0 gated solely on >= 3.5 GiB RAM (no artificial license block)
    worker_6gb = StillOnnxMattingWorker(
        cache_dir=tmp_path / "cache",
        runtime_profile="6gb_studio",
        inference_fn=_fake_infer,
    )
    with pytest.raises(MattingValidationError, match="ram_insufficient"):
        worker_6gb.matte_still(
            src_img, requested_model="bria-rmbg-2.0", available_ram_gib=2.0
        )
    res_rmbg = worker_6gb.matte_still(
        src_img, requested_model="bria-rmbg-2.0", available_ram_gib=4.0
    )
    assert res_rmbg["model_id"] == "rmbg-2.0"

    # Unknown model names still rejected cleanly on both profiles
    with pytest.raises(MattingValidationError, match="Unknown matting model"):
        worker_4gb.matte_still(
            src_img, requested_model="unknown-matting-xyz", allow_4gb_override=True
        )
    with pytest.raises(MattingValidationError, match="Unknown matting model"):
        worker_6gb.matte_still(
            src_img, requested_model="unknown-matting-xyz", allow_4gb_override=True
        )


def test_still_onnx_worker_rejects_video_symlink_traversal_oversize_and_decompression_bomb(
    tmp_path: Path,
) -> None:
    assert frozenset({".png", ".jpg", ".jpeg", ".webp"}) == ALLOWED_STILL_EXTS
    assert MAX_INPUT_IMAGE_BYTES == 25 * 1024 * 1024
    assert MAX_IMAGE_DIMENSION == 4096

    worker = StillOnnxMattingWorker(
        cache_dir=tmp_path / "cache",
        inference_fn=lambda _raw, _info: _make_png_bytes(4, 4),
    )

    # 1. Video / animated extensions explicitly rejected
    for ext in (".mp4", ".mov", ".mkv", ".webm", ".gif"):
        vid = tmp_path / f"clip{ext}"
        vid.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        with pytest.raises(MattingValidationError, match="still-only"):
            worker.validate_still_input(vid)

    # 2. Symlink escape rejected
    real_img = tmp_path / "real.png"
    real_img.write_bytes(_make_png_bytes(16, 16))
    sym_img = tmp_path / "link.png"
    sym_img.symlink_to(real_img)
    with pytest.raises(MattingValidationError, match="Symlink"):
        worker.validate_still_input(sym_img)

    # 3. Path traversal (`..`) rejected
    sub_dir = tmp_path / "sub"
    sub_dir.mkdir()
    with pytest.raises(MattingValidationError, match="traversal"):
        worker.validate_still_input(sub_dir / ".." / "real.png")

    # 4. Escaping allowed_root rejected
    outside = tmp_path / "outside.png"
    outside.write_bytes(_make_png_bytes(16, 16))
    with pytest.raises(MattingValidationError, match="allowed_root"):
        worker.validate_still_input(outside, allowed_root=sub_dir)

    # 5. Oversized (>25 MiB) rejected via sparse file (no RAM bloat in test)
    huge_img = tmp_path / "huge.png"
    with huge_img.open("wb") as fh:
        fh.write(_make_png_bytes(16, 16))
        fh.truncate(MAX_INPUT_IMAGE_BYTES + 1)
    with pytest.raises(MattingValidationError, match="exceeds max size"):
        worker.validate_still_input(huge_img)

    # 6. Decompression bomb header (8192x8192 PNG IHDR) rejected BEFORE decoding
    bomb_img = tmp_path / "bomb_8k.png"
    bomb_img.write_bytes(_make_png_bytes(8192, 8192, header_only=True))
    with pytest.raises(MattingValidationError, match="8192x8192"):
        worker.validate_still_input(bomb_img)


def test_validate_still_input_dir_fd_walk_rejects_ancestor_symlinks_and_accepts_nested_real_path(
    tmp_path: Path,
) -> None:
    worker = StillOnnxMattingWorker(
        cache_dir=tmp_path / "cache",
        inference_fn=lambda _raw, _info: _make_png_bytes(4, 4),
    )
    png_bytes = _make_png_bytes(32, 24)

    root = tmp_path / "allowed_root"
    root.mkdir()

    # 1. Intermediate symlink pointing OUTSIDE allowed_root -> rejected by dir_fd O_NOFOLLOW walk
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "p.png").write_bytes(png_bytes)
    (root / "sub_link").symlink_to(outside_dir)
    with pytest.raises(MattingValidationError, match="Symlink"):
        worker.validate_still_input(root / "sub_link" / "p.png", allowed_root=root)

    # 2. Intermediate symlink pointing INSIDE allowed_root -> also rejected by dir_fd O_NOFOLLOW!
    real_sub = root / "real_sub"
    real_sub.mkdir()
    (real_sub / "p.png").write_bytes(png_bytes)
    (root / "in_link").symlink_to(real_sub)
    with pytest.raises(MattingValidationError, match="Symlink"):
        worker.validate_still_input(root / "in_link" / "p.png", allowed_root=root)

    # 3. Leaf symlink inside allowed_root -> rejected by dir_fd O_NOFOLLOW
    (real_sub / "leaf_link.png").symlink_to(real_sub / "p.png")
    with pytest.raises(MattingValidationError, match="Symlink"):
        worker.validate_still_input(real_sub / "leaf_link.png", allowed_root=root)

    # 4. Real nested directory path inside allowed_root succeeds (absolute and relative)
    nested_dir = root / "nested" / "dir"
    nested_dir.mkdir(parents=True)
    nested_png = nested_dir / "p.png"
    nested_png.write_bytes(png_bytes)

    resolved_abs, read_abs = worker.validate_still_input(nested_png, allowed_root=root)
    assert resolved_abs == nested_png.resolve()
    assert read_abs == png_bytes

    resolved_rel, read_rel = worker.validate_still_input(
        Path("nested/dir/p.png"),
        allowed_root=root,
    )
    assert resolved_rel == nested_png.resolve()
    assert read_rel == png_bytes


def test_still_onnx_worker_cas_hit_atomic_0600_and_runtime_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src_bytes = _make_png_bytes(24, 24, rgba=(250, 204, 21, 255))
    src_img = tmp_path / "speaker.png"
    src_img.write_bytes(src_bytes)
    cutout_bytes = _make_png_bytes(24, 24, rgba=(56, 189, 248, 220))
    calls = 0

    def _counting_infer(raw: bytes, info: dict[str, Any]) -> bytes:
        nonlocal calls
        calls += 1
        assert raw == src_bytes
        assert info["onnx_cpu_mem_arena"] is False
        return cutout_bytes

    cache_dir = tmp_path / "cas_cache"
    out_copy = tmp_path / "exports" / "speaker_cutout.png"
    worker = StillOnnxMattingWorker(
        cache_dir=cache_dir,
        runtime_profile="4gb_safe",
        inference_fn=_counting_infer,
    )

    first = worker.matte_still(src_img, output_path=out_copy)
    assert first["ok"] is True
    assert first["cache_hit"] is False
    assert first["cache_key"] == compute_matting_cache_key(src_bytes, "modnet")
    assert calls == 1
    assert out_copy.is_file()
    assert out_copy.read_bytes() == cutout_bytes

    cached_png = cache_dir / f"{first['cache_key']}.png"
    cached_meta = cache_dir / f"{first['cache_key']}.json"
    assert cached_png.is_file()
    assert cached_meta.is_file()
    assert stat.S_IMODE(cached_png.stat().st_mode) == 0o400
    assert stat.S_IMODE(cached_meta.stat().st_mode) == 0o600
    assert stat.S_IMODE(out_copy.stat().st_mode) == 0o400

    # Second call: 100% CAS hit, zero inference calls
    out_copy_2 = tmp_path / "exports" / "speaker_cutout_2.png"
    second = worker.matte_still(src_img, output_path=out_copy_2)
    assert second["ok"] is True
    assert second["cache_hit"] is True
    assert second["cache_key"] == first["cache_key"]
    assert second["bytes"] == len(cutout_bytes)
    assert calls == 1
    assert out_copy_2.read_bytes() == cutout_bytes

    # Missing onnxruntime raises MattingRuntimeUnavailableError with pre-cut PNG fallback guidance
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    real_worker = StillOnnxMattingWorker(cache_dir=tmp_path / "uncached")
    with pytest.raises(MattingRuntimeUnavailableError, match="pre-cut alpha PNG.*depth_cutout"):
        real_worker.matte_still(src_img)

    # CLI exit codes: 0 on real checkpoint-keyed CAS hit, 2 on validation/unknown-model error,
    # 3 on missing runtime or missing checkpoint (never falls back to image-only CAS hit)
    from persiancraft.providers.media.matting import ALLOWED_MATTING_MODELS
    from persiancraft.workers.onnx_matting import (
        _build_preprocess_signature,
        compute_checkpoint_fingerprint,
    )

    fake_modnet_ckpt = tmp_path / "weights" / "modnet.onnx"
    fake_modnet_ckpt.parent.mkdir(parents=True, exist_ok=True)
    fake_modnet_ckpt.write_bytes(b"FAKE_MODNET_CKPT_V1")
    ckpt_key = compute_matting_cache_key(
        src_bytes,
        "modnet",
        checkpoint_fingerprint=compute_checkpoint_fingerprint(fake_modnet_ckpt),
        preprocess_signature=_build_preprocess_signature(ALLOWED_MATTING_MODELS["modnet"]),
    )
    (cache_dir / f"{ckpt_key}.png").write_bytes(cutout_bytes)
    os.chmod(cache_dir / f"{ckpt_key}.png", 0o400)

    rc_no_ckpt = main(["--input", str(src_img), "--cache-dir", str(cache_dir)])
    assert rc_no_ckpt == 3

    rc_ok = main(
        [
            "--input",
            str(src_img),
            "--cache-dir",
            str(cache_dir),
            "--model",
            "modnet",
            "--model-path",
            str(fake_modnet_ckpt),
        ]
    )
    assert rc_ok == 0

    rc_val = main(
        ["--input", str(src_img), "--cache-dir", str(cache_dir), "--model", "unknown-matting-xyz"]
    )
    assert rc_val == 2

    rc_rt = main(["--input", str(src_img), "--cache-dir", str(tmp_path / "empty_cas")])
    assert rc_rt == 3


@pytest.mark.asyncio
async def test_matte_still_governed_heavy_lock_denial_cas_bypass_and_cancel_safety(
    tmp_path: Path,
) -> None:
    src_img = tmp_path / "speaker.png"
    src_img.write_bytes(_make_png_bytes(16, 16))
    cutout_bytes = _make_png_bytes(16, 16, rgba=(100, 200, 255, 255))

    # 1. Low-RAM governor denies cache miss before running inference
    low_gov, low_db = _make_governor(tmp_path / "low", free_ram_mib=128.0, min_free_ram_mib=512)
    infer_calls = 0

    def _infer_once(_raw: bytes, _info: dict[str, Any]) -> bytes:
        nonlocal infer_calls
        infer_calls += 1
        return cutout_bytes

    worker = StillOnnxMattingWorker(cache_dir=tmp_path / "gov_cache", inference_fn=_infer_once)
    try:
        with pytest.raises(InsufficientResourcesError, match="free RAM"):
            await worker.matte_still_governed(src_img, governor=low_gov)
        assert infer_calls == 0
    finally:
        low_db.close_all()

    # 2. Healthy governor acquires heavy lock on cache miss, then holds lock across CancelledError!
    ok_gov, ok_db = _make_governor(tmp_path / "ok", free_ram_mib=2048.0, free_disk_gib=20.0)
    entered_thread = threading.Event()
    release_thread = threading.Event()
    observed_stage: list[str | None] = []

    def _blocking_infer(_raw: bytes, _info: dict[str, Any]) -> bytes:
        observed_stage.append(ok_gov.active_stage)
        entered_thread.set()
        release_thread.wait(timeout=5.0)
        return cutout_bytes

    blocking_worker = StillOnnxMattingWorker(
        cache_dir=tmp_path / "cancel_cache",
        inference_fn=_blocking_infer,
    )
    try:
        task = asyncio.create_task(blocking_worker.matte_still_governed(src_img, governor=ok_gov))
        await asyncio.to_thread(entered_thread.wait, 5.0)
        assert entered_thread.is_set()
        assert observed_stage == ["onnx_still_matting"]

        # Cancel the outer task while worker thread is still busy
        task.cancel()
        await asyncio.sleep(0.05)

        # Heavy lock MUST still be held until the background thread settles!
        contender_acquired = False

        async def _contender() -> None:
            nonlocal contender_acquired
            async with ok_gov.acquire_heavy_lock("contender_stage"):
                contender_acquired = True

        contender_task = asyncio.create_task(_contender())
        await asyncio.sleep(0.05)
        assert contender_acquired is False, "Heavy lock released prematurely before thread settled!"

        # Release the worker thread; cancelled task finishes cleanly and contender then acquires
        release_thread.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(contender_task, timeout=2.0)
        assert contender_acquired is True

        # 3. Now that cache is populated, CAS hit bypasses heavy lock even on low-RAM governor!
        low_gov2, low_db2 = _make_governor(
            tmp_path / "low2", free_ram_mib=64.0, free_disk_gib=0.1
        )
        try:
            hit = await blocking_worker.matte_still_governed(src_img, governor=low_gov2)
            assert hit["ok"] is True
            assert hit["cache_hit"] is True
        finally:
            low_db2.close_all()
    finally:
        ok_db.close_all()


# ---------------------------------------------------------------------------
# 3. Depth Cutout Scene Plugin (`depth_cutout.mjs`), Registry & Capsules
# ---------------------------------------------------------------------------


def test_depth_cutout_registered_in_capsules_syntax_and_oxlint() -> None:
    assert "depth_cutout" in REGISTERED_SCENE_TYPES

    capsule = GenreCapsuleV1(
        id="talking_head_depth",
        name="Talking Head Depth",
        description="3-layer depth text-behind-speaker preset",
        default_style_pack_id="editorial_noir_gold",
        default_scene_type="depth_cutout",
        recommended_scene_types=["depth_cutout", "kinetic_typo"],
    )
    assert capsule.default_scene_type == "depth_cutout"

    for js_file in (SCENES_DIR / "depth_cutout.mjs", SCENES_DIR / "registry.mjs"):
        proc = _run_node(["--check", str(js_file)])
        assert proc.returncode == 0, f"node --check failed on {js_file.name}: {proc.stderr}"

    depth_src = (SCENES_DIR / "depth_cutout.mjs").read_text(encoding="utf-8")
    for forbidden in (
        "innerHTML",
        "Math.random",
        "requestAnimationFrame",
        "setTimeout",
        "letterSpacing",
        "letter-spacing",
    ):
        assert forbidden not in depth_src

    if OXLINT_BIN is not None:
        ox = subprocess.run(  # noqa: S603
            [OXLINT_BIN, "renderer/scenes/depth_cutout.mjs", "renderer/scenes/registry.mjs"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert ox.returncode == 0, f"oxlint failed:\n{ox.stdout}\n{ox.stderr}"


def test_depth_cutout_3layer_zorder_allowlist_determinism_and_persian_rtl_integrity() -> None:
    registry_url = (SCENES_DIR / "registry.mjs").as_uri()
    depth_url = (SCENES_DIR / "depth_cutout.mjs").as_uri()
    script = f"""
import {{
  SCENE_TYPES,
  SCENE_REGISTRY,
  getSceneRenderer,
  normalizeTheme,
}} from {json.dumps(registry_url)};
import {{ SCENE_ID, renderScene }} from {json.dumps(depth_url)};

function makeMockCtx() {{
  const calls = [];
  const noopGrad = {{ addColorStop() {{}} }};
  return {{
    calls,
    fillStyle: "",
    globalAlpha: 1,
    createLinearGradient() {{ return noopGrad; }},
    createRadialGradient() {{ return noopGrad; }},
    fillRect(...a) {{ calls.push(["fillRect", ...a]); }},
    save() {{}},
    restore() {{}},
  }};
}}

function makeMockDoc() {{
  class MockNode {{
    constructor(tag) {{
      this.tagName = tag;
      this.children = [];
      this.attributes = {{}};
      this.style = {{}};
      this.className = "";
      this._text = "";
      this.ownerDocument = doc;
    }}
    get firstChild() {{ return this.children[0] || null; }}
    set textContent(v) {{ this._text = String(v); this.children = []; }}
    get textContent() {{
      if (this.children.length === 0) return this._text;
      return this.children.map((c) => c.textContent).join("");
    }}
    setAttribute(k, v) {{ this.attributes[k] = String(v); }}
    getAttribute(k) {{ return this.attributes[k] ?? null; }}
    appendChild(child) {{ this.children.push(child); return child; }}
    removeChild(child) {{
      const i = this.children.indexOf(child);
      if (i >= 0) this.children.splice(i, 1);
      return child;
    }}
    replaceChildren() {{ this.children = []; }}
  }}
  const doc = {{ createElement(tag) {{ return new MockNode(tag.toLowerCase()); }} }};
  return doc;
}}

function walkCollect(root) {{
  const layers = {{}};
  const imgs = [];
  const spans = [];
  const walk = (n) => {{
    const layerRole = n.getAttribute("data-depth-layer");
    if (layerRole) {{
      layers[layerRole] = {{
        className: n.className,
        zIndex: Number(n.style.zIndex),
        dir: n.getAttribute("dir"),
        lang: n.getAttribute("lang"),
        textContent: n.textContent,
      }};
    }}
    if (n.tagName === "img") {{
      imgs.push({{
        className: n.className,
        src: n.getAttribute("src"),
        transform: n.style.transform,
      }});
    }}
    if (n.tagName === "span") {{
      spans.push(n.textContent);
    }}
    for (const c of n.children || []) walk(c);
  }};
  walk(root);
  return {{ layers, imgs, spans }};
}}

const doc = makeMockDoc();
const theme = normalizeTheme({{ id: "editorial_noir_gold" }}, null);
const headlineText = "برمی‌گردم هوش مصنوعی";
const assets = {{
  "cutouts/speaker.png": "/tmp/speaker.png",
  "backgrounds/studio.jpg": "/tmp/studio.jpg",
}};

// 1. Allowlisted cutout + background -> 3 ordered layers (1 < 2 < 3), zero per-char spans
const hostA = doc.createElement("div");
const ctxA = makeMockCtx();
const outA = renderScene(ctxA, hostA, {{
  width: 1080,
  height: 1920,
  fps: 30,
  localTimeMs: 1200,
  durationMs: 3000,
  progress: 0.4,
  theme,
  assets,
  beat: {{
    id: "dc_1",
    scene_type: "depth_cutout",
    props: {{
      headline: headlineText,
      kicker: "تحلیل ویژه",
      cutout_url: "cutouts/speaker.png",
      background_url: "/assets/backgrounds/studio.jpg",
    }},
  }},
}});
const snapA = walkCollect(hostA);

// Determinism check: identical seek time produces identical output
const hostB = doc.createElement("div");
const outB = renderScene(makeMockCtx(), hostB, {{
  width: 1080,
  height: 1920,
  fps: 30,
  localTimeMs: 1200,
  durationMs: 3000,
  progress: 0.4,
  theme,
  assets,
  beat: {{
    id: "dc_1",
    scene_type: "depth_cutout",
    props: {{
      headline: headlineText,
      kicker: "تحلیل ویژه",
      cutout_url: "cutouts/speaker.png",
      background_url: "/assets/backgrounds/studio.jpg",
    }},
  }},
}});
const snapB = walkCollect(hostB);

// 2. Security: undeclared / traversal / external / file:// URLs render ZERO <img> tags
const blockedCases = [
  {{ name: "undeclared", cutout_url: "cutouts/unlisted.png", assets }},
  {{ name: "traversal", cutout_url: "../secret.png", assets }},
  {{ name: "http_evil", cutout_url: "http://evil.com/x.png", assets }},
  {{ name: "file_scheme", cutout_url: "file:///etc/passwd", assets }},
  {{ name: "empty_assets", cutout_url: "/assets/cutouts/speaker.png", assets: {{}} }},
  {{ name: "missing_assets", cutout_url: "/assets/cutouts/speaker.png" }},
];
const blockedResults = {{}};
for (const c of blockedCases) {{
  const h = doc.createElement("div");
  const st = {{
    width: 1080,
    height: 1920,
    fps: 30,
    localTimeMs: 600,
    durationMs: 2000,
    theme,
    beat: {{
      id: "blk_" + c.name,
      scene_type: "depth_cutout",
      props: {{ headline: headlineText, cutout_url: c.cutout_url }},
    }},
  }};
  if (c.assets !== undefined) st.assets = c.assets;
  const r = renderScene(makeMockCtx(), h, st);
  const w = walkCollect(h);
  blockedResults[c.name] = {{ hasCutout: r.hasCutout, imgCount: w.imgs.length }};
}}

console.log(JSON.stringify({{
  sceneId: SCENE_ID,
  inSceneTypes: SCENE_TYPES.includes("depth_cutout"),
  inRegistry: Object.hasOwn(SCENE_REGISTRY, "depth_cutout"),
  resolvedSameFn: getSceneRenderer("depth_cutout") === renderScene,
  drawCalls: ctxA.calls.length,
  outA,
  snapA,
  deterministic:
    JSON.stringify({{ out: outA, snap: snapA }}) ===
    JSON.stringify({{ out: outB, snap: snapB }}),
  blockedResults,
}}));
"""
    res = _run_node_esm_json(script)
    assert res["sceneId"] == "depth_cutout"
    assert res["inSceneTypes"] is True
    assert res["inRegistry"] is True
    assert res["resolvedSameFn"] is True
    assert res["drawCalls"] > 0
    assert res["deterministic"] is True

    layers = res["snapA"]["layers"]
    assert layers["bg"]["zIndex"] == 1
    assert layers["text"]["zIndex"] == 2
    assert layers["subject"]["zIndex"] == 3
    assert layers["bg"]["zIndex"] < layers["text"]["zIndex"] < layers["subject"]["zIndex"]
    assert layers["text"]["dir"] == "rtl"
    assert layers["text"]["lang"] == "fa"
    assert "برمی‌گردم هوش مصنوعی" in layers["text"]["textContent"]
    assert res["snapA"]["spans"] == []  # ZERO per-character <span> splits!

    img_srcs = [img["src"] for img in res["snapA"]["imgs"]]
    assert img_srcs == ["/assets/backgrounds/studio.jpg", "/assets/cutouts/speaker.png"]

    for case_name, outcome in res["blockedResults"].items():
        assert outcome["hasCutout"] is False, f"{case_name} should reject cutout_url"
        assert outcome["imgCount"] == 0, f"{case_name} must render 0 <img> tags"


def test_depth_cutout_live_headless_chrome_zindex_and_pixels(tmp_path: Path) -> None:
    chrome_bin = _discover_live_chrome()
    if chrome_bin is None:
        pytest.skip("Headless Chrome not installed on host")

    assets_dir = tmp_path / "assets"
    cutouts_dir = assets_dir / "cutouts"
    cutouts_dir.mkdir(parents=True)
    cutout_png = cutouts_dir / "speaker.png"
    bg_png = cutouts_dir / "bg.png"
    cutout_png.write_bytes(_make_png_bytes(160, 240, rgba=(244, 63, 94, 235)))
    bg_png.write_bytes(_make_png_bytes(160, 240, rgba=(15, 23, 42, 255)))

    bundle: dict[str, Any] = {
        "composition_graph": {
            "schema_version": "1.0",
            "project_id": "v20-w3b-depth-live",
            "width": 540,
            "height": 960,
            "fps": 30,
            "total_duration_ms": 2000,
            "safe_zone_profile": "universal",
            "safe_area": {"x": 30, "y": 125, "width": 420, "height": 560},
            "layers": [],
        },
        "assets": {
            "cutouts/speaker.png": str(cutout_png),
            "cutouts/bg.png": str(bg_png),
        },
        "beats": [
            {
                "id": "depth_beat_1",
                "scene_type": "depth_cutout",
                "start_ms": 0,
                "end_ms": 2000,
                "transition_in": "cut",
                "props": {
                    "kicker": "فصل جدید",
                    "headline": "برمی‌گردم هوش مصنوعی",
                    "cutout_url": "cutouts/speaker.png",
                    "background_url": "cutouts/bg.png",
                },
            }
        ],
    }

    # 1. Live Chromium CDP DOM computed-style verification (real z-index 1 < 2 < 3 + loaded <img>)
    inspect_script = f"""
import {{ spawn }} from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {{ setTimeout as delay }} from "node:timers/promises";
import {{
  allocateEphemeralPort,
  buildChromeFlags,
  createStageServer,
  resolveChromeExecutable,
  terminateChildProcess,
}} from {json.dumps(CDP_PIPE_MJS.as_uri())};

const bundle = {json.dumps(bundle, ensure_ascii=False)};
const allowlist = new Map([
  ["cutouts/speaker.png", {json.dumps(str(cutout_png))}],
  ["cutouts/bg.png", {json.dumps(str(bg_png))}],
]);
const srv = await createStageServer(allowlist, 0);
const debugPort = await allocateEphemeralPort();
const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "pc-depth-cdp-"));
const chromeBin = resolveChromeExecutable();
const flags = buildChromeFlags(srv.port, {{
  width: 540,
  height: 960,
  remoteDebuggingPort: debugPort,
  userDataDir,
  noSandbox: true,
}});
const stageUrl = `http://127.0.0.1:${{srv.port}}/templates/stage.html`;
const chrome = spawn(chromeBin, [...flags, stageUrl], {{
  stdio: "ignore",
  detached: true,
}});

async function waitForPageTarget(port, proc) {{
  for (let i = 0; i < 250; i += 1) {{
    if (proc && (proc.exitCode !== null || proc.signalCode !== null)) {{
      throw new Error(`Chrome exited early (code=${{proc.exitCode}}, sig=${{proc.signalCode}})`);
    }}
    try {{
      const r = await fetch(`http://127.0.0.1:${{port}}/json/list`, {{
        signal: AbortSignal.timeout(2000),
      }});
      if (r.ok) {{
        const list = await r.json();
        const page = list.find((t) => t.type === "page" && t.webSocketDebuggerUrl);
        if (page) return page.webSocketDebuggerUrl;
      }}
    }} catch {{}}
    await delay(100);
  }}
  throw new Error("Timed out waiting for Chrome CDP target");
}}

let ws = null;
try {{
  const wsUrl = await waitForPageTarget(debugPort, chrome);
  ws = new WebSocket(wsUrl);
  await new Promise((res, rej) => {{
    ws.addEventListener("open", res, {{ once: true }});
    ws.addEventListener("error", rej, {{ once: true }});
  }});
  let seq = 0;
  const pending = new Map();
  ws.addEventListener("message", (ev) => {{
    const msg = JSON.parse(String(ev.data));
    if (msg.id && pending.has(msg.id)) {{
      const {{ resolve, reject }} = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) reject(new Error(msg.error.message));
      else resolve(msg.result);
    }}
  }});
  const send = (method, params = {{}}) => new Promise((resolve, reject) => {{
    const id = ++seq;
    pending.set(id, {{ resolve, reject }});
    ws.send(JSON.stringify({{ id, method, params }}));
  }});

  await send("Runtime.enable");
  for (let i = 0; i < 50; i += 1) {{
    const ready = await send("Runtime.evaluate", {{
      expression: "Boolean(window.__PERSIANCRAFT_READY__)",
      returnByValue: true,
    }});
    if (ready?.result?.value) break;
    await delay(80);
  }}

  const evalRes = await send("Runtime.evaluate", {{
    awaitPromise: true,
    returnByValue: true,
    expression: `(async () => {{
      window.__PERSIANCRAFT_LOAD__(${{JSON.stringify(bundle)}});
      window.__PERSIANCRAFT_SEEK__(1000);
      const imgs = Array.from(document.querySelectorAll("#sc-scene-root img"));
      await Promise.all(imgs.map((img) => img.complete ? Promise.resolve() : new Promise((r) => {{
        img.addEventListener("load", r, {{ once: true }});
        img.addEventListener("error", r, {{ once: true }});
      }})));
      const bg = document.querySelector("#sc-scene-root .sc-depth-bg");
      const text = document.querySelector("#sc-scene-root .sc-depth-text");
      const subj = document.querySelector("#sc-scene-root .sc-depth-subject");
      const cutImg = document.querySelector("#sc-scene-root .sc-depth-cutout-img");
      return {{
        bgZ: Number(getComputedStyle(bg).zIndex),
        textZ: Number(getComputedStyle(text).zIndex),
        subjectZ: Number(getComputedStyle(subj).zIndex),
        textDir: text.getAttribute("dir"),
        textLang: text.getAttribute("lang"),
        headlineSpans: text.querySelectorAll("h1 span").length,
        cutoutLoaded: Boolean(cutImg && cutImg.complete && cutImg.naturalWidth === 160),
        imgCount: imgs.length,
      }};
    }})()`,
  }});
  console.log(JSON.stringify(evalRes.result.value));
}} finally {{
  if (ws) ws.close();
  await terminateChildProcess(chrome, {{ processGroup: true }});
  await srv.close();
  try {{
    fs.rmSync(userDataDir, {{ recursive: true, force: true, maxRetries: 5, retryDelay: 100 }});
  }} catch {{}}
}}
"""
    live_dom = _run_node_esm_json(inspect_script, timeout=45)
    assert live_dom["bgZ"] == 1
    assert live_dom["textZ"] == 2
    assert live_dom["subjectZ"] == 3
    assert live_dom["bgZ"] < live_dom["textZ"] < live_dom["subjectZ"]
    assert live_dom["textDir"] == "rtl"
    assert live_dom["textLang"] == "fa"
    assert live_dom["headlineSpans"] == 0
    assert live_dom["cutoutLoaded"] is True
    assert live_dom["imgCount"] == 2

    # 2. Live pixel render via cdp_pipe.mjs --preview-frames 0,1200
    bundle_path = tmp_path / "depth_bundle.json"
    bundle_path.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    out_preview = tmp_path / "depth_frame.jpg"
    env = dict(os.environ)
    env["PERSIANCRAFT_ASSETS_ROOT"] = str(assets_dir)
    env["PERSIANCRAFT_CHROME_NO_SANDBOX"] = "1"
    proc = _run_node(
        [
            str(CDP_PIPE_MJS),
            "--bundle",
            str(bundle_path),
            "--output",
            str(out_preview),
            "--preview-frames",
            "0,1200",
        ],
        timeout=60,
        env=env,
    )
    assert proc.returncode == 0, f"cdp_pipe preview-frames failed:\n{proc.stderr}"
    report = json.loads(proc.stdout)
    assert report["mode"] == "preview_frames"
    assert report["frame_count"] == 2
    frames = [Path(p).read_bytes() for p in report["output_paths"]]
    assert all(len(f) > 2_000 for f in frames)
    assert frames[0] != frames[1], "Rendered depth_cutout frames at 0ms and 1200ms should differ"


def test_m4_4gb_safe_consistently_gates_all_over_150mb_models_including_rmbg(
    tmp_path: Path,
) -> None:
    from persiancraft.providers.media.matting import CommercialMattingProvider

    provider = CommercialMattingProvider()
    src_img = tmp_path / "portrait_m4.png"
    src_img.write_bytes(_make_png_bytes(16, 16))
    worker_4gb = StillOnnxMattingWorker(
        cache_dir=tmp_path / "m4_cas",
        runtime_profile="4gb_safe",
        inference_fn=lambda _raw, _info: _make_png_bytes(16, 16, rgba=(1, 2, 3, 255)),
    )

    # Even with ample RAM (6.0 GiB), ALL >150 MB models require allow_4gb_override=True on 4gb_safe
    for heavy_model in ("rmbg-2.0", "bria-rmbg-2.0", "ben2", "birefnet-general-lite"):
        with pytest.raises(ValueError, match="allow_4gb_override"):
            provider.select_model(
                "4gb_safe",
                requested_model=heavy_model,
                allow_4gb_override=False,
                available_ram_gib=6.0,
            )
        with pytest.raises(MattingValidationError, match="allow_4gb_override"):
            worker_4gb.matte_still(
                src_img,
                requested_model=heavy_model,
                allow_4gb_override=False,
                available_ram_gib=6.0,
            )

    # modnet (26 MB) remains allowed on 4gb_safe without override
    assert provider.select_model("4gb_safe", requested_model="modnet")["model_id"] == "modnet"
    assert worker_4gb.matte_still(src_img, requested_model="modnet")["model_id"] == "modnet"

    # With allow_4gb_override=True, rmbg-2.0 still enforces >= 3.5 GiB RAM and succeeds at 4.0 GiB
    with pytest.raises(ValueError, match="ram_insufficient"):
        provider.select_model(
            "4gb_safe",
            requested_model="rmbg-2.0",
            allow_4gb_override=True,
            available_ram_gib=2.0,
        )
    ok_rmbg = worker_4gb.matte_still(
        src_img,
        requested_model="rmbg-2.0",
        allow_4gb_override=True,
        available_ram_gib=4.0,
    )
    assert ok_rmbg["model_id"] == "rmbg-2.0"


@pytest.mark.asyncio
async def test_m5_heavy_matting_models_spawn_isolated_subprocess_with_ort_env_and_cas(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src_bytes = _make_png_bytes(16, 16, rgba=(90, 120, 150, 255))
    src_img = tmp_path / "hero_m5.png"
    src_img.write_bytes(src_bytes)
    cutout_bytes = _make_png_bytes(16, 16, rgba=(12, 34, 56, 200))

    spawned_calls: list[tuple[list[str], dict[str, Any]]] = []
    child_input_paths: list[Path] = []

    from persiancraft.providers.media.matting import ALLOWED_MATTING_MODELS
    from persiancraft.workers.onnx_matting import (
        _build_preprocess_signature,
        compute_checkpoint_fingerprint,
    )

    fake_heavy_weights: dict[str, Path] = {}
    for hm in ("rmbg-2.0", "ben2", "birefnet-general-lite"):
        wp = tmp_path / "m5_weights" / f"{hm}.onnx"
        wp.parent.mkdir(parents=True, exist_ok=True)
        wp.write_bytes(f"FAKE_HEAVY_{hm}".encode())
        fake_heavy_weights[hm] = wp

    def _fake_subprocess_run(
        cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        spawned_calls.append((list(cmd), dict(kwargs)))
        input_path_val = Path(cmd[cmd.index("--input") + 1])
        child_input_paths.append(input_path_val)
        staged_bytes = input_path_val.read_bytes()
        cache_dir_val = Path(cmd[cmd.index("--cache-dir") + 1])
        model_val = cmd[cmd.index("--model") + 1]
        model_path_val = Path(cmd[cmd.index("--model-path") + 1])
        cache_key = compute_matting_cache_key(
            staged_bytes,
            model_val,
            checkpoint_fingerprint=compute_checkpoint_fingerprint(model_path_val),
            preprocess_signature=_build_preprocess_signature(ALLOWED_MATTING_MODELS[model_val]),
        )
        cache_dir_val.mkdir(parents=True, exist_ok=True)
        cas_png = cache_dir_val / f"{cache_key}.png"
        cas_png.write_bytes(cutout_bytes)
        os.chmod(cas_png, 0o400)
        final_path = cas_png
        if "--output" in cmd:
            out_p = Path(cmd[cmd.index("--output") + 1])
            out_p.parent.mkdir(parents=True, exist_ok=True)
            os.link(cas_png, out_p)
            final_path = out_p
        payload = {
            "ok": True,
            "cache_hit": False,
            "cache_key": cache_key,
            "model_id": model_val,
            "license": "MIT" if model_val != "rmbg-2.0" else "BRIA-RMBG-2.0-NonCommercial",
            "onnx_cpu_mem_arena": False,
            "onnx_mem_pattern": False,
            "cutout_path": str(final_path),
            "bytes": len(cutout_bytes),
        }
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=json.dumps(payload), stderr=""
        )

    monkeypatch.setattr(subprocess, "run", _fake_subprocess_run)

    cache_dir = tmp_path / "m5_cas"
    worker = StillOnnxMattingWorker(
        cache_dir=cache_dir,
        runtime_profile="6gb_studio",
        available_ram_gib=4.5,
        model_path_resolver=lambda mid: fake_heavy_weights.get(mid),
    )

    for heavy_model in ("rmbg-2.0", "ben2", "birefnet-general-lite"):
        out_file = tmp_path / "exports" / f"{heavy_model}.png"
        res = worker.matte_still(
            src_img,
            requested_model=heavy_model,
            output_path=out_file,
        )
        assert res["ok"] is True
        assert res["model_id"] == heavy_model
        assert res["cache_hit"] is False
        cas_png = cache_dir / f"{res['cache_key']}.png"
        assert os.path.samefile(out_file, cas_png)

    assert len(spawned_calls) == 3
    for cmd, kw in spawned_calls:
        assert cmd[:3] == [sys.executable, "-m", "persiancraft.workers.onnx_matting"]
        assert kw.get("shell") is False
        sub_env = kw["env"]
        assert sub_env["OMP_NUM_THREADS"] == "2"
        assert sub_env["OPENBLAS_NUM_THREADS"] == "1"
        assert sub_env["MKL_NUM_THREADS"] == "1"
        assert sub_env["PERSIANCRAFT_ONNX_DISABLE_MEM_ARENA"] == "1"

    # CAS hit bypasses subprocess entirely (0 new spawns) and keeps os.link hardlink CAS
    out_hit = tmp_path / "exports" / "rmbg_hit.png"
    hit_res = worker.matte_still(src_img, requested_model="rmbg-2.0", output_path=out_hit)
    assert hit_res["cache_hit"] is True
    assert len(spawned_calls) == 3
    assert os.path.samefile(out_hit, cache_dir / f"{hit_res['cache_key']}.png")

    # Governed miss spawns isolated subprocess under ResourceGovernor with single disk read
    # across BOTH parent and child (child reads private staged snapshot, never reopens src_img).
    gov, db = _make_governor(tmp_path / "m5_gov", free_ram_mib=4608.0, free_disk_gib=20.0)
    try:
        gov_worker = StillOnnxMattingWorker(
            cache_dir=tmp_path / "m5_gov_cas",
            runtime_profile="6gb_studio",
            model_path_resolver=lambda mid: fake_heavy_weights.get(mid),
        )
        read_count = 0
        src_resolved = src_img.resolve()
        orig_os_open = os.open

        def _counting_os_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
            nonlocal read_count
            try:
                if Path(path).resolve() == src_resolved:
                    read_count += 1
            except OSError:
                pass
            return orig_os_open(path, flags, *args, **kwargs)

        monkeypatch.setattr(os, "open", _counting_os_open)
        gov_res = await gov_worker.matte_still_governed(
            src_img,
            governor=gov,
            requested_model="rmbg-2.0",
        )
        assert gov_res["ok"] is True
        assert gov_res["model_id"] == "rmbg-2.0"
        assert read_count == 1
        assert len(spawned_calls) == 4
        assert child_input_paths[-1] != src_resolved
        assert not child_input_paths[-1].exists()  # private staging dir cleaned up after exit
    finally:
        db.close_all()

    # Injected session_factory keeps in-process path (independent of installed PIL/numpy/models)
    import importlib as _importlib
    import types as _types

    sf_calls = 0

    def _dummy_session_factory(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal sf_calls
        sf_calls += 1
        return object()

    fake_rmbg_weights = tmp_path / "weights" / "rmbg_custom.onnx"
    fake_rmbg_weights.parent.mkdir(parents=True, exist_ok=True)
    fake_rmbg_weights.write_bytes(b"FAKE_RMBG_WEIGHTS")
    monkeypatch.delenv("PERSIANCRAFT_MATTING_MODELS_DIR", raising=False)
    monkeypatch.delenv("PERSIANCRAFT_MATTING_MODEL_PATH", raising=False)
    orig_import_module = _importlib.import_module

    def _stub_import_module(name: str, package: str | None = None) -> Any:
        if name in ("PIL.Image", "numpy"):
            return _types.SimpleNamespace()
        return orig_import_module(name, package)

    monkeypatch.setattr(_importlib, "import_module", _stub_import_module)
    inproc_worker = StillOnnxMattingWorker(
        cache_dir=tmp_path / "m5_inproc_cas",
        runtime_profile="6gb_studio",
        available_ram_gib=4.5,
        session_factory=_dummy_session_factory,
        model_path_resolver=lambda _mid: fake_rmbg_weights,
    )
    with pytest.raises(MattingRuntimeUnavailableError):
        inproc_worker.matte_still(src_img, requested_model="rmbg-2.0")
    assert len(spawned_calls) == 4
    assert sf_calls == 1


@pytest.mark.asyncio
async def test_pr46_matting_cas_cleanup_governor_post_eviction_model_path_and_toctou(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from persiancraft.providers.media import matting as matting_mod

    src_a = _make_png_bytes(16, 16, rgba=(10, 20, 30, 255))
    src_b = _make_png_bytes(16, 16, rgba=(200, 100, 50, 255))
    cutout_a = _make_png_bytes(16, 16, rgba=(5, 15, 25, 200))
    src_img = tmp_path / "subject.png"
    src_img.write_bytes(src_a)

    # 1. #21 + #39: Read-only 0o400 CAS + second hit to same output leaves zero .tmp_link_* files
    #    and tampered CAS blob is rejected via output_sha256 integrity check.
    cache_dir = tmp_path / "cas_ro"
    export_out = tmp_path / "exports" / "same_target.png"
    infer_runs = 0

    def _infer_a(_raw: bytes, _info: dict[str, Any]) -> bytes:
        nonlocal infer_runs
        infer_runs += 1
        return cutout_a

    ro_worker = StillOnnxMattingWorker(
        cache_dir=cache_dir,
        runtime_profile="4gb_safe",
        inference_fn=_infer_a,
    )
    r1 = ro_worker.matte_still(src_img, output_path=export_out)
    cas_png = cache_dir / f"{r1['cache_key']}.png"
    assert stat.S_IMODE(cas_png.stat().st_mode) == 0o400
    assert os.path.samefile(export_out, cas_png)
    initial_nlink = cas_png.stat().st_nlink

    # Second cache hit to the EXACT same output_path -> no-op, zero .tmp_link_* leftovers!
    r2 = ro_worker.matte_still(src_img, output_path=export_out)
    assert r2["cache_hit"] is True
    assert infer_runs == 1
    assert cas_png.stat().st_nlink == initial_nlink
    assert list(export_out.parent.glob(".tmp_link_*")) == []

    # If a privileged caller mutates the blob in place with another valid PNG, CAS rejects it
    os.chmod(cas_png, 0o600)
    cas_png.write_bytes(src_b)
    os.chmod(cas_png, 0o400)
    r3 = ro_worker.matte_still(src_img, output_path=export_out)
    assert r3["cache_hit"] is False
    assert infer_runs == 2
    assert export_out.read_bytes() == cutout_a

    # 2. #22: Post-eviction governor limits enforced on automatic selection in 6gb_studio
    #    (a) Pre-lock 2.4 GiB (modnet) -> post-eviction 2.55 GiB (< 2.6 GiB BiRefNet floor):
    #        MUST NOT launch BiRefNet; stays admitted as modnet.
    monkeypatch.setattr(matting_mod, "_detect_available_ram_gib", lambda: 2.4)
    gov_255, db_255 = _make_governor(tmp_path / "gov_255", free_ram_mib=2.55 * 1024.0)
    gov_255.settings.birefnet_min_free_ram_gib = 2.6
    seen_models: list[str] = []

    def _record_infer(_raw: bytes, info: dict[str, Any]) -> bytes:
        seen_models.append(str(info["model_id"]))
        return cutout_a

    auto_worker_1 = StillOnnxMattingWorker(
        cache_dir=tmp_path / "auto_cas_1",
        runtime_profile="6gb_studio",
        inference_fn=_record_infer,
    )
    try:
        res_255 = await auto_worker_1.matte_still_governed(src_img, governor=gov_255)
        assert res_255["model_id"] == "modnet"
        assert seen_models[-1] == "modnet"
    finally:
        db_255.close_all()

    #    (b) Pre-lock 3.0 GiB (birefnet) -> post-eviction drops to 2.0 GiB:
    #        MUST downgrade cleanly to modnet instead of failing on BiRefNet floor!
    monkeypatch.setattr(matting_mod, "_detect_available_ram_gib", lambda: 3.0)
    gov_200, db_200 = _make_governor(tmp_path / "gov_200", free_ram_mib=2.0 * 1024.0)
    gov_200.settings.birefnet_min_free_ram_gib = 2.6
    auto_worker_2 = StillOnnxMattingWorker(
        cache_dir=tmp_path / "auto_cas_2",
        runtime_profile="6gb_studio",
        inference_fn=_record_infer,
    )
    try:
        res_200 = await auto_worker_2.matte_still_governed(src_img, governor=gov_200)
        assert res_200["model_id"] == "modnet"
        assert seen_models[-1] == "modnet"
    finally:
        db_200.close_all()

    #    (c) Pre-lock 2.0 GiB -> post-eviction rises to 3.0 GiB (>= 2.6 GiB BiRefNet floor):
    #        admits birefnet-general-lite cleanly.
    monkeypatch.setattr(matting_mod, "_detect_available_ram_gib", lambda: 2.0)
    gov_300, db_300 = _make_governor(tmp_path / "gov_300", free_ram_mib=3.0 * 1024.0)
    gov_300.settings.birefnet_min_free_ram_gib = 2.6
    auto_worker_3 = StillOnnxMattingWorker(
        cache_dir=tmp_path / "auto_cas_3",
        runtime_profile="6gb_studio",
        inference_fn=_record_infer,
    )
    try:
        res_300 = await auto_worker_3.matte_still_governed(src_img, governor=gov_300)
        assert res_300["model_id"] == "birefnet-general-lite"
        assert seen_models[-1] == "birefnet-general-lite"
    finally:
        db_300.close_all()

    # 3. #23 + #24: Exact resolved model file forwarded via --model-path + TOCTOU snapshot
    #    and mismatched child cache_key rejection.
    models_dir = tmp_path / "custom_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    custom_onnx = models_dir / "custom.onnx"
    canonical_onnx = models_dir / "birefnet-general-lite.onnx"
    custom_onnx.write_bytes(b"CUSTOM_WEIGHTS")
    canonical_onnx.write_bytes(b"CANONICAL_WEIGHTS")

    captured_cmds: list[tuple[list[str], dict[str, str]]] = []

    birefnet_pp = _build_preprocess_signature(
        {
            "model_id": "birefnet-general-lite",
            **matting_mod.ALLOWED_MATTING_MODELS["birefnet-general-lite"],
        }
    )

    def _toctou_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_cmds.append((list(cmd), dict(kwargs["env"])))
        # Simulate concurrent replacement of original src_img with src_b during handoff!
        src_img.write_bytes(src_b)
        staged_p = Path(cmd[cmd.index("--input") + 1])
        staged_data = staged_p.read_bytes()
        assert staged_data == src_a  # Child MUST see validated snapshot A, not mutated B!
        mp_arg = Path(cmd[cmd.index("--model-path") + 1]) if "--model-path" in cmd else None
        ck = compute_matting_cache_key(
            staged_data,
            "birefnet-general-lite",
            checkpoint_fingerprint=compute_checkpoint_fingerprint(mp_arg),
            preprocess_signature=birefnet_pp if mp_arg is not None else None,
        )
        cdir = Path(cmd[cmd.index("--cache-dir") + 1])
        cdir.mkdir(parents=True, exist_ok=True)
        out_cas = cdir / f"{ck}.png"
        out_cas.write_bytes(cutout_a)
        os.chmod(out_cas, 0o400)
        payload = {
            "ok": True,
            "cache_hit": False,
            "cache_key": ck,
            "model_id": "birefnet-general-lite",
            "license": "MIT",
            "onnx_cpu_mem_arena": False,
            "onnx_mem_pattern": False,
            "cutout_path": str(out_cas),
            "bytes": len(cutout_a),
        }
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=json.dumps(payload), stderr=""
        )

    sub_worker = StillOnnxMattingWorker(
        cache_dir=tmp_path / "sub_cas",
        runtime_profile="6gb_studio",
        available_ram_gib=3.0,
        model_path_resolver=lambda _mid: custom_onnx,
        subprocess_runner=_toctou_runner,
    )
    res_sub = sub_worker.matte_still(src_img, requested_model="birefnet-general-lite")
    expected_custom_key = compute_matting_cache_key(
        src_a,
        "birefnet-general-lite",
        checkpoint_fingerprint=compute_checkpoint_fingerprint(custom_onnx),
        preprocess_signature=birefnet_pp,
    )
    assert res_sub["cache_key"] == expected_custom_key
    last_cmd, last_env = captured_cmds[-1]
    assert "--model-path" in last_cmd
    assert last_cmd[last_cmd.index("--model-path") + 1] == str(custom_onnx)
    assert last_env["PERSIANCRAFT_MATTING_MODEL_PATH"] == str(custom_onnx)
    assert last_env["PERSIANCRAFT_MATTING_MODEL_ID"] == "birefnet-general-lite"

    # Mismatched cache_key emitted by child MUST fail closed!
    def _bad_key_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        payload = {
            "ok": True,
            "cache_hit": False,
            "cache_key": compute_matting_cache_key(src_a, "birefnet-general-lite"),
            "model_id": "birefnet-general-lite",
            "cutout_path": str(tmp_path / "wrong.png"),
            "bytes": len(cutout_a),
        }
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=json.dumps(payload), stderr=""
        )

    bad_worker = StillOnnxMattingWorker(
        cache_dir=tmp_path / "bad_cas",
        runtime_profile="6gb_studio",
        available_ram_gib=3.0,
        subprocess_runner=_bad_key_runner,
        model_path_resolver=lambda _mid: custom_onnx,
    )
    # src_img now contains src_b, while child lies and returns src_a's cache_key -> rejected!
    with pytest.raises(MattingRuntimeUnavailableError, match="cache_key/model mismatch"):
        bad_worker.matte_still(src_img, requested_model="birefnet-general-lite")

    # 4. #38 + R2 Minor: Model metadata carries verified per-model normalization parameters
    assert matting_mod.ALLOWED_MATTING_MODELS["modnet"]["norm_mean"] == (0.5, 0.5, 0.5)
    assert matting_mod.ALLOWED_MATTING_MODELS["modnet"]["norm_std"] == (0.5, 0.5, 0.5)
    assert matting_mod.ALLOWED_MATTING_MODELS["ben2"]["norm_mean"] == (0.0, 0.0, 0.0)
    assert matting_mod.ALLOWED_MATTING_MODELS["ben2"]["norm_std"] == (1.0, 1.0, 1.0)
    for model_key in ("birefnet-general-lite", "rmbg-2.0"):
        assert matting_mod.ALLOWED_MATTING_MODELS[model_key]["norm_mean"] == (0.485, 0.456, 0.406)
        assert matting_mod.ALLOWED_MATTING_MODELS[model_key]["norm_std"] == (0.229, 0.224, 0.225)


def test_pr46_r2_matting_env_binding_checkpoint_cache_key_legacy_chmod_and_auto_weights(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #46 R2: #13 env binding, #14 checkpoint-scoped cache key, CWE-732 0o400, auto weights."""
    from persiancraft.providers.media import matting as matting_mod

    src_bytes = _make_png_bytes(16, 16, rgba=(30, 60, 90, 255))
    cutout_a = _make_png_bytes(16, 16, rgba=(10, 200, 10, 220))
    cutout_b = _make_png_bytes(16, 16, rgba=(220, 20, 20, 220))
    src_img = tmp_path / "subject_r2.png"
    src_img.write_bytes(src_bytes)

    weights_dir = tmp_path / "r2_weights"
    weights_dir.mkdir()
    rmbg_onnx = weights_dir / "rmbg_v2.onnx"
    biref_a = weights_dir / "biref_a.onnx"
    biref_b = weights_dir / "biref_b.onnx"
    rmbg_onnx.write_bytes(b"RMBG_WEIGHTS_BYTES_V2")
    biref_a.write_bytes(b"BIREFNET_CHECKPOINT_A_V1")
    biref_b.write_bytes(b"BIREFNET_CHECKPOINT_B_V2_DIFFERENT")

    # 1. #13: Unbound PERSIANCRAFT_MATTING_MODEL_PATH must NEVER bleed into other models;
    #    bound PERSIANCRAFT_MATTING_MODEL_ID and per-model env vars apply strictly to their ID.
    monkeypatch.delenv("PERSIANCRAFT_MATTING_MODELS_DIR", raising=False)
    monkeypatch.delenv("PERSIANCRAFT_MATTING_MODEL_ID", raising=False)
    monkeypatch.delenv("PERSIANCRAFT_MATTING_MODEL_PATH_BIREFNET_GENERAL_LITE", raising=False)
    monkeypatch.setenv("PERSIANCRAFT_MATTING_MODEL_PATH", str(rmbg_onnx))

    env_worker = StillOnnxMattingWorker(
        cache_dir=tmp_path / "env_cas",
        runtime_profile="6gb_studio",
        available_ram_gib=4.0,
    )
    assert env_worker._resolve_model_weights_path("modnet") is None
    assert env_worker._resolve_model_weights_path("rmbg-2.0") is None

    monkeypatch.setenv("PERSIANCRAFT_MATTING_MODEL_ID", "bria-rmbg-2.0")
    assert env_worker._resolve_model_weights_path("rmbg-2.0") == rmbg_onnx
    assert env_worker._resolve_model_weights_path("modnet") is None
    assert env_worker._resolve_model_weights_path("birefnet-general-lite") is None

    monkeypatch.setenv("PERSIANCRAFT_MATTING_MODEL_PATH_BIREFNET_GENERAL_LITE", str(biref_a))
    assert env_worker._resolve_model_weights_path("birefnet-general-lite") == biref_a
    assert env_worker._resolve_model_weights_path("modnet") is None
    monkeypatch.delenv("PERSIANCRAFT_MATTING_MODEL_PATH", raising=False)
    monkeypatch.delenv("PERSIANCRAFT_MATTING_MODEL_ID", raising=False)
    monkeypatch.delenv("PERSIANCRAFT_MATTING_MODEL_PATH_BIREFNET_GENERAL_LITE", raising=False)

    # CLI --model-path without --model or with --model auto fails validation (exit 2)
    assert main(["--input", str(src_img), "--model-path", str(biref_a)]) == 2
    assert main(["--input", str(src_img), "--model", "auto", "--model-path", str(biref_a)]) == 2

    # 2. #14: Checkpoint fingerprint + preprocess signature isolate CAS across A.onnx vs B.onnx
    #    while unchanged weights still hit CAS cleanly.
    biref_info = {
        "model_id": "birefnet-general-lite",
        **matting_mod.ALLOWED_MATTING_MODELS["birefnet-general-lite"],
    }
    biref_pp = _build_preprocess_signature(biref_info)
    alt_pp = _build_preprocess_signature({**biref_info, "norm_mean": (0.0, 0.0, 0.0)})
    assert biref_pp != alt_pp

    shared_cas = tmp_path / "ckpt_cas"
    spawn_log: list[Path] = []

    def _ckpt_subprocess_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        staged_in = Path(cmd[cmd.index("--input") + 1])
        mp = Path(cmd[cmd.index("--model-path") + 1])
        cdir = Path(cmd[cmd.index("--cache-dir") + 1])
        spawn_log.append(mp)
        blob = cutout_a if mp == biref_a else cutout_b
        ck = compute_matting_cache_key(
            staged_in.read_bytes(),
            "birefnet-general-lite",
            checkpoint_fingerprint=compute_checkpoint_fingerprint(mp),
            preprocess_signature=biref_pp,
        )
        cdir.mkdir(parents=True, exist_ok=True)
        out_cas = cdir / f"{ck}.png"
        out_cas.write_bytes(blob)
        os.chmod(out_cas, 0o400)
        final_p = out_cas
        if "--output" in cmd:
            target_p = Path(cmd[cmd.index("--output") + 1])
            target_p.parent.mkdir(parents=True, exist_ok=True)
            os.link(out_cas, target_p)
            final_p = target_p
        payload = {
            "ok": True,
            "cache_hit": False,
            "cache_key": ck,
            "model_id": "birefnet-general-lite",
            "license": "MIT",
            "onnx_cpu_mem_arena": False,
            "onnx_mem_pattern": False,
            "cutout_path": str(final_p),
            "bytes": len(blob),
        }
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=json.dumps(payload), stderr=""
        )

    worker_a = StillOnnxMattingWorker(
        cache_dir=shared_cas,
        runtime_profile="6gb_studio",
        available_ram_gib=3.0,
        model_path_resolver=lambda _mid: biref_a,
        subprocess_runner=_ckpt_subprocess_runner,
    )
    out_a1 = tmp_path / "out_a1.png"
    res_a1 = worker_a.matte_still(
        src_img, requested_model="birefnet-general-lite", output_path=out_a1
    )
    assert res_a1["cache_hit"] is False
    assert out_a1.read_bytes() == cutout_a

    # Repeat with SAME weights A -> CAS hit, zero extra subprocess runs
    out_a2 = tmp_path / "out_a2.png"
    res_a2 = worker_a.matte_still(
        src_img, requested_model="birefnet-general-lite", output_path=out_a2
    )
    assert res_a2["cache_hit"] is True
    assert res_a2["cache_key"] == res_a1["cache_key"]
    assert out_a2.read_bytes() == cutout_a
    assert len(spawn_log) == 1

    # Switch to weights B -> MUST miss A's CAS entry and return B's cutout
    worker_b = StillOnnxMattingWorker(
        cache_dir=shared_cas,
        runtime_profile="6gb_studio",
        available_ram_gib=3.0,
        model_path_resolver=lambda _mid: biref_b,
        subprocess_runner=_ckpt_subprocess_runner,
    )
    out_b1 = tmp_path / "out_b1.png"
    res_b1 = worker_b.matte_still(
        src_img, requested_model="birefnet-general-lite", output_path=out_b1
    )
    assert res_b1["cache_hit"] is False
    assert res_b1["cache_key"] != res_a1["cache_key"]
    assert out_b1.read_bytes() == cutout_b
    assert len(spawn_log) == 2

    # 3. CWE-732 + legacy writable CAS hardening: pre-existing 0o600 blob becomes 0o400 on hit
    legacy_cas = tmp_path / "legacy_cas"
    legacy_cas.mkdir()
    legacy_key = compute_matting_cache_key(src_bytes, "modnet")
    legacy_png = legacy_cas / f"{legacy_key}.png"
    legacy_png.write_bytes(cutout_a)
    os.chmod(legacy_png, 0o600)
    legacy_out = tmp_path / "exports" / "legacy_hit.png"
    legacy_worker = StillOnnxMattingWorker(
        cache_dir=legacy_cas,
        runtime_profile="4gb_safe",
        inference_fn=lambda _raw, _info: cutout_b,
    )
    legacy_res = legacy_worker.matte_still(src_img, output_path=legacy_out)
    assert legacy_res["cache_hit"] is True
    assert stat.S_IMODE(legacy_png.stat().st_mode) == 0o400
    assert stat.S_IMODE(legacy_out.stat().st_mode) == 0o400
    assert os.path.samefile(legacy_png, legacy_out)

    # 4. Auto weight-aware fallback on 6gb_studio when only BiRefNet weights are installed
    auto_models = tmp_path / "auto_models"
    auto_models.mkdir()
    installed_biref = auto_models / "birefnet-general-lite.onnx"
    installed_biref.write_bytes(b"INSTALLED_BIREF_WEIGHTS")
    monkeypatch.setenv("PERSIANCRAFT_MATTING_MODELS_DIR", str(auto_models))
    auto_seen: list[str] = []

    def _auto_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        mid = cmd[cmd.index("--model") + 1]
        auto_seen.append(mid)
        staged_in = Path(cmd[cmd.index("--input") + 1])
        mp = Path(cmd[cmd.index("--model-path") + 1])
        cdir = Path(cmd[cmd.index("--cache-dir") + 1])
        ck = compute_matting_cache_key(
            staged_in.read_bytes(),
            mid,
            checkpoint_fingerprint=compute_checkpoint_fingerprint(mp),
            preprocess_signature=biref_pp,
        )
        cdir.mkdir(parents=True, exist_ok=True)
        out_cas = cdir / f"{ck}.png"
        out_cas.write_bytes(cutout_a)
        os.chmod(out_cas, 0o400)
        payload = {
            "ok": True,
            "cache_hit": False,
            "cache_key": ck,
            "model_id": mid,
            "license": "MIT",
            "onnx_cpu_mem_arena": False,
            "onnx_mem_pattern": False,
            "cutout_path": str(out_cas),
            "bytes": len(cutout_a),
        }
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=json.dumps(payload), stderr=""
        )

    auto_worker = StillOnnxMattingWorker(
        cache_dir=tmp_path / "auto_cas",
        runtime_profile="6gb_studio",
        available_ram_gib=4.0,
        subprocess_runner=_auto_runner,
    )
    auto_res = auto_worker.matte_still(src_img)
    assert auto_res["model_id"] == "birefnet-general-lite"
    assert auto_seen == ["birefnet-general-lite"]

    # Explicit rmbg-2.0 request without weights stays strict (does NOT silently downgrade)
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    strict_worker = StillOnnxMattingWorker(
        cache_dir=tmp_path / "strict_cas",
        runtime_profile="6gb_studio",
        available_ram_gib=4.0,
        _in_subprocess=True,
    )
    with pytest.raises(MattingRuntimeUnavailableError):
        strict_worker.matte_still(src_img, requested_model="rmbg-2.0")


@pytest.mark.asyncio
async def test_pr46_r3_missing_checkpoint_never_hits_image_only_cas_and_governed_auto_off_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from persiancraft.providers.media.matting import ALLOWED_MATTING_MODELS
    from persiancraft.workers.onnx_matting import (
        _build_preprocess_signature,
        compute_checkpoint_fingerprint,
    )

    src_bytes = _make_png_bytes(16, 16, rgba=(40, 80, 120, 255))
    cutout_bytes = _make_png_bytes(16, 16, rgba=(10, 250, 10, 220))
    src_img = tmp_path / "r3_subject.png"
    src_img.write_bytes(src_bytes)

    # Seed an image-only CAS entry (no checkpoint fingerprint)
    cas_dir = tmp_path / "r3_cas"
    cas_dir.mkdir(parents=True, exist_ok=True)
    img_only_key = compute_matting_cache_key(src_bytes, "modnet")
    (cas_dir / f"{img_only_key}.png").write_bytes(cutout_bytes)
    os.chmod(cas_dir / f"{img_only_key}.png", 0o400)

    # Real worker with NO checkpoint MUST raise MattingRuntimeUnavailableError
    # (never serve an image-only CAS entry).
    monkeypatch.delenv("PERSIANCRAFT_MATTING_MODELS_DIR", raising=False)
    monkeypatch.delenv("PERSIANCRAFT_MATTING_MODEL_PATH", raising=False)
    no_ckpt_worker = StillOnnxMattingWorker(
        cache_dir=cas_dir,
        runtime_profile="4gb_safe",
        model_path_resolver=lambda _mid: None,
    )
    with pytest.raises(MattingRuntimeUnavailableError, match="missing or unreadable"):
        no_ckpt_worker.matte_still(src_img)

    # Explicit requested_model="auto" in matte_still_governed normalizes to auto-selection
    # AND runs checkpoint fingerprinting + CAS lookup off the event loop via asyncio.to_thread.
    biref_weights = tmp_path / "r3_weights" / "birefnet-general-lite.onnx"
    biref_weights.parent.mkdir(parents=True, exist_ok=True)
    biref_weights.write_bytes(b"FAKE_BIREFNET_R3_WEIGHTS")
    biref_key = compute_matting_cache_key(
        src_bytes,
        "birefnet-general-lite",
        checkpoint_fingerprint=compute_checkpoint_fingerprint(biref_weights),
        preprocess_signature=_build_preprocess_signature(
            ALLOWED_MATTING_MODELS["birefnet-general-lite"]
        ),
    )
    (cas_dir / f"{biref_key}.png").write_bytes(cutout_bytes)
    os.chmod(cas_dir / f"{biref_key}.png", 0o400)

    off_loop_calls: list[str] = []
    orig_to_thread = asyncio.to_thread

    async def _recording_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        off_loop_calls.append(getattr(func, "__name__", repr(func)))
        return await orig_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", _recording_to_thread)

    gov, db = _make_governor(tmp_path / "r3_gov", free_ram_mib=4608.0, free_disk_gib=20.0)
    try:
        auto_gov_worker = StillOnnxMattingWorker(
            cache_dir=cas_dir,
            runtime_profile="6gb_studio",
            model_path_resolver=(
                lambda mid: biref_weights if mid == "birefnet-general-lite" else None
            ),
        )
        res = await auto_gov_worker.matte_still_governed(
            src_img,
            governor=gov,
            requested_model="auto",
        )
        assert res["ok"] is True
        assert res["cache_hit"] is True
        assert res["model_id"] == "birefnet-general-lite"
        assert "_lookup_effective_cas_hit" in off_loop_calls
    finally:
        db.close_all()
