"""Unit, security-attack, and Hypothesis fuzz tests for portable Brand Pack .zip import/export."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import stat
import struct
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import persiancraft.core.brand_pack as brand_pack_mod
from persiancraft.core.brand_pack import (
    BRAND_PACK_MANIFEST_FILENAME,
    MAX_BRAND_PACK_FILES,
    BrandPackManifestV1,
    BrandPackSecurityError,
    BrandPackValidationError,
    export_brand_pack_zip,
    import_brand_pack_zip,
    validate_and_read_zip_member_bytes,
    validate_svg_bytes,
)
from persiancraft.core.capsules import GenreCapsuleV1
from persiancraft.core.domain import BrandKitSpec
from persiancraft.core.themes import load_theme_pack, validate_theme_pack

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config"

# Minimal valid 1x1 transparent PNG
MINIMAL_PNG = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89"
    b"\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01\r\n-\xb4"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)

SAFE_SVG = (
    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">'
    b'<rect x="4" y="4" width="56" height="56" rx="10" fill="#141210" stroke="#D4AF37"/>'
    b'<circle cx="32" cy="32" r="14" fill="#D4AF37"/>'
    b"</svg>"
)


def _minimal_valid_theme_v1() -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "id": "noir_custom",
        "name": "Noir Custom",
        "description": "Clean minimal v1 theme pack",
        "palette": {
            "background": "#0B0A09",
            "surface": "#141210",
            "primary": "#D4AF37",
            "accent": "#F3D37A",
            "text_primary": "#FAF6EE",
            "text_muted": "#BDB2A4",
        },
    }


def _build_raw_zip(
    path: Path,
    entries: list[tuple[str, bytes, dict[str, Any] | None]],
) -> Path:
    """Write a zip archive with exact entry metadata overrides for security testing."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data, overrides in entries:
            zi = zipfile.ZipInfo(filename="placeholder")
            zi.filename = name
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (stat.S_IFREG | 0o644) << 16
            if overrides:
                for key, val in overrides.items():
                    setattr(zi, key, val)
            zf.writestr(zi, data)
    return path


def _minimal_manifest_bytes(
    pack_id: str = "test_pack",
    *,
    theme_pack_file: str = "theme_pack.json",
    assets: dict[str, str] | None = None,
    sha256_manifest: dict[str, str] | None = None,
) -> bytes:
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "id": pack_id,
        "name": "Test Brand Pack",
        "version": "1.0.0",
        "theme_pack_file": theme_pack_file,
        "assets": assets or {},
        "sha256_manifest": sha256_manifest or {},
    }
    return json.dumps(payload).encode("utf-8")


def _assert_no_leftover_stage_dirs(parent_dir: Path) -> None:
    leftovers = [
        p.name
        for p in parent_dir.iterdir()
        if p.name.startswith(".brand_pack_stage_") or p.name.startswith(".brand_pack_backup_")
    ]
    assert leftovers == [], f"Unexpected staging/backup leftovers: {leftovers}"


# ---------------------------------------------------------------------------
# 1. Round-Trip, Determinism, and Overwrite Atomicity Tests
# ---------------------------------------------------------------------------


def test_export_import_round_trip_and_deterministic_reproducibility(tmp_path: Path) -> None:
    src_assets = tmp_path / "src_assets"
    src_assets.mkdir()
    png_file = src_assets / "badge.png"
    svg_file = src_assets / "logo.svg"
    png_file.write_bytes(MINIMAL_PNG)
    svg_file.write_bytes(SAFE_SVG)

    brand_kit = BrandKitSpec(
        id="noir_dispatch_kit",
        name="Noir Dispatch Brand Kit",
        default_lang="fa",
        style_pack_id="editorial_noir_gold",
        safe_zone_profile="youtube_shorts",
    )

    zip_a = tmp_path / "export_a.zip"
    zip_b = tmp_path / "export_b.zip"

    common_kwargs: dict[str, Any] = {
        "pack_id": "editorial_noir_bundle",
        "name": "Editorial Noir Bundle",
        "version": "2.0.0-rc.1",
        "description": "Portable editorial brand theme pack with logo and badge",
        "theme_pack": "editorial_noir_gold",
        "config_dir": CONFIG_DIR,
        "brand_kit": brand_kit,
        "genre_capsule": "editorial_news",
        "assets": {"badge": png_file, "logo": svg_file},
    }

    res_a = export_brand_pack_zip(zip_a, **common_kwargs)
    res_b = export_brand_pack_zip(zip_b, **common_kwargs)

    assert res_a["ok"] is True
    assert res_a["id"] == "editorial_noir_bundle"
    assert res_a["file_count"] == 6  # manifest + theme + brand_kit + capsule + 2 assets
    assert res_a["sha256"] == res_b["sha256"]
    assert res_a["zip_bytes"] == res_b["zip_bytes"]
    assert zip_a.read_bytes() == zip_b.read_bytes()

    target_dir = tmp_path / "installed_packs"
    imp = import_brand_pack_zip(zip_a, target_dir)

    assert imp["ok"] is True
    assert imp["id"] == "editorial_noir_bundle"
    assert imp["name"] == "Editorial Noir Bundle"
    assert imp["version"] == "2.0.0-rc.1"
    assert imp["theme_pack_id"] == "editorial_noir_gold"
    assert imp["has_brand_kit"] is True
    assert imp["has_genre_capsule"] is True
    assert imp["asset_count"] == 2
    assert imp["total_bytes"] > 0

    pack_dir = Path(imp["pack_dir"])
    assert pack_dir == (target_dir / "editorial_noir_bundle").resolve()
    _assert_no_leftover_stage_dirs(target_dir.parent)

    # Verify extracted manifest, SHA-256 digests, theme tokens, brand kit, capsule, and assets
    manifest = BrandPackManifestV1.model_validate_json(
        (pack_dir / BRAND_PACK_MANIFEST_FILENAME).read_text(encoding="utf-8")
    )
    assert manifest.sha256_manifest == imp["sha256_manifest"]
    for rel_path, expected_sha in manifest.sha256_manifest.items():
        actual_file = pack_dir / rel_path
        assert actual_file.is_file()
        assert hashlib.sha256(actual_file.read_bytes()).hexdigest() == expected_sha

    extracted_theme = validate_theme_pack(
        json.loads((pack_dir / manifest.theme_pack_file).read_text(encoding="utf-8"))
    )
    assert extracted_theme["id"] == "editorial_noir_gold"
    assert extracted_theme["css_vars"]["--sc-primary"] == "#D4AF37"

    assert manifest.brand_kit_file is not None
    extracted_bk = BrandKitSpec.model_validate_json(
        (pack_dir / manifest.brand_kit_file).read_text(encoding="utf-8")
    )
    assert extracted_bk.id == "noir_dispatch_kit"

    assert manifest.genre_capsule_file is not None
    extracted_cap = GenreCapsuleV1.model_validate_json(
        (pack_dir / manifest.genre_capsule_file).read_text(encoding="utf-8")
    )
    assert extracted_cap.id == "editorial_news"

    assert (pack_dir / "assets" / "badge.png").read_bytes() == MINIMAL_PNG
    assert (pack_dir / "assets" / "logo.svg").read_bytes() == SAFE_SVG

    # overwrite=False must refuse and keep original files untouched
    sentinel = pack_dir / "sentinel.txt"
    sentinel.write_text("keep-me", encoding="utf-8")
    with pytest.raises(FileExistsError):
        import_brand_pack_zip(zip_a, target_dir, overwrite=False)
    assert sentinel.read_text(encoding="utf-8") == "keep-me"
    _assert_no_leftover_stage_dirs(target_dir.parent)

    # overwrite=True atomically replaces the installed pack
    zip_v2 = tmp_path / "export_v2.zip"
    export_brand_pack_zip(
        zip_v2,
        pack_id="editorial_noir_bundle",
        name="Editorial Noir Bundle v2",
        version="2.1.0",
        theme_pack=load_theme_pack("editorial_noir_gold", config_dir=CONFIG_DIR),
        assets={"logo": svg_file},
    )
    imp_v2 = import_brand_pack_zip(zip_v2, target_dir, overwrite=True)
    assert imp_v2["version"] == "2.1.0"
    assert imp_v2["asset_count"] == 1
    assert not sentinel.exists()
    assert (pack_dir / "assets" / "logo.svg").read_bytes() == SAFE_SVG
    _assert_no_leftover_stage_dirs(target_dir.parent)


def test_overwrite_rollback_preserves_existing_pack_on_commit_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zip_v1 = tmp_path / "v1.zip"
    zip_v2 = tmp_path / "v2.zip"
    export_brand_pack_zip(
        zip_v1,
        pack_id="atomic_pack",
        name="Atomic v1",
        version="1.0.0",
        theme_pack=_minimal_valid_theme_v1(),
    )
    export_brand_pack_zip(
        zip_v2,
        pack_id="atomic_pack",
        name="Atomic v2",
        version="2.0.0",
        theme_pack=_minimal_valid_theme_v1(),
    )
    target_dir = tmp_path / "packs"
    import_brand_pack_zip(zip_v1, target_dir)

    real_rename = Path.rename
    calls = {"n": 0}

    def _flaky_rename(self: Path, target: Path) -> Path:
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("Simulated disk failure during commit")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", _flaky_rename)
    with pytest.raises(OSError, match="Simulated disk failure"):
        import_brand_pack_zip(zip_v2, target_dir, overwrite=True)

    # Existing v1 pack must be intact and zero staging dirs left
    manifest = json.loads((target_dir / "atomic_pack" / "manifest.json").read_text("utf-8"))
    assert manifest["version"] == "1.0.0"
    _assert_no_leftover_stage_dirs(target_dir.parent)


# ---------------------------------------------------------------------------
# 2. Zero-Trust Zip Security Attack Suite
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "hostile_path",
    [
        "../evil.json",
        "assets/../../outside.png",
        "/etc/passwd",
        "C:\\evil.png",
        "assets\\sub.png",
        "a\x00b.json",
        "assets/./logo.png",
        "assets//logo.png",
        "C:evil.png",
        "assets/bad\nname.png",
        "assets/spoof\u202ename.png",
        "assets/payload.html",
        "nested.zip",
    ],
)
def test_zip_slip_and_hostile_paths_rejected_with_zero_side_effects(
    tmp_path: Path, hostile_path: str
) -> None:
    malicious_zip = _build_raw_zip(
        tmp_path / "hostile_path.zip",
        [
            ("manifest.json", _minimal_manifest_bytes(), None),
            ("theme_pack.json", json.dumps(_minimal_valid_theme_v1()).encode("utf-8"), None),
            (hostile_path, b'{"pwn": true}', None),
        ],
    )
    target_dir = tmp_path / "target"
    with pytest.raises(BrandPackSecurityError):
        import_brand_pack_zip(malicious_zip, target_dir)

    assert not target_dir.exists() or list(target_dir.iterdir()) == []
    assert not (tmp_path / "evil.json").exists()
    assert not (tmp_path / "outside.png").exists()
    _assert_no_leftover_stage_dirs(tmp_path)


def test_symlink_and_fifo_entries_rejected(tmp_path: Path) -> None:
    symlink_zip = _build_raw_zip(
        tmp_path / "symlink.zip",
        [
            ("manifest.json", _minimal_manifest_bytes(), None),
            ("theme_pack.json", json.dumps(_minimal_valid_theme_v1()).encode("utf-8"), None),
            (
                "assets/link.png",
                b"/etc/passwd",
                {"external_attr": (stat.S_IFLNK | 0o777) << 16},
            ),
        ],
    )
    with pytest.raises(BrandPackSecurityError, match="Symlink or special file"):
        import_brand_pack_zip(symlink_zip, tmp_path / "out_sym")

    fifo_zip = _build_raw_zip(
        tmp_path / "fifo.zip",
        [
            ("manifest.json", _minimal_manifest_bytes(), None),
            ("theme_pack.json", json.dumps(_minimal_valid_theme_v1()).encode("utf-8"), None),
            (
                "assets/pipe.png",
                b"",
                {"external_attr": (stat.S_IFIFO | 0o600) << 16},
            ),
        ],
    )
    with pytest.raises(BrandPackSecurityError, match="Symlink or special file"):
        import_brand_pack_zip(fifo_zip, tmp_path / "out_fifo")

    # Symlink archive path on disk also rejected
    valid_zip = tmp_path / "real.zip"
    export_brand_pack_zip(
        valid_zip,
        pack_id="ok_pack",
        name="OK Pack",
        theme_pack=_minimal_valid_theme_v1(),
    )
    link_zip = tmp_path / "link.zip"
    link_zip.symlink_to(valid_zip)
    with pytest.raises(BrandPackSecurityError, match="Symlink archive"):
        import_brand_pack_zip(link_zip, tmp_path / "out_link")


def test_duplicate_entry_shadowing_rejected(tmp_path: Path) -> None:
    theme_bytes = json.dumps(_minimal_valid_theme_v1()).encode("utf-8")
    dup_zip = _build_raw_zip(
        tmp_path / "dup.zip",
        [
            ("manifest.json", _minimal_manifest_bytes(), None),
            ("theme_pack.json", theme_bytes, None),
            ("theme_pack.json", theme_bytes, None),
        ],
    )
    with pytest.raises(BrandPackSecurityError, match="Duplicate archive entry"):
        import_brand_pack_zip(dup_zip, tmp_path / "out_dup")

    case_dup_zip = _build_raw_zip(
        tmp_path / "case_dup.zip",
        [
            ("manifest.json", _minimal_manifest_bytes(), None),
            ("theme_pack.json", theme_bytes, None),
            ("THEME_PACK.JSON", theme_bytes, None),
        ],
    )
    with pytest.raises(BrandPackSecurityError, match="Duplicate archive entry"):
        import_brand_pack_zip(case_dup_zip, tmp_path / "out_case_dup")


def test_file_count_bomb_rejected(tmp_path: Path) -> None:
    entries: list[tuple[str, bytes, dict[str, Any] | None]] = [
        ("manifest.json", _minimal_manifest_bytes(), None),
        ("theme_pack.json", json.dumps(_minimal_valid_theme_v1()).encode("utf-8"), None),
    ]
    for i in range(MAX_BRAND_PACK_FILES - 1):  # 2 + 63 = 65 > 64
        entries.append((f"assets/f_{i:03d}.png", MINIMAL_PNG, None))

    bomb_zip = _build_raw_zip(tmp_path / "count_bomb.zip", entries)
    with pytest.raises(BrandPackSecurityError, match="file count"):
        import_brand_pack_zip(bomb_zip, tmp_path / "out_count")


def test_decompression_ratio_zip_bomb_rejected_without_oom(tmp_path: Path) -> None:
    # 5 MiB of zeros compresses via DEFLATE to ~5 KiB (>1000:1 decompression ratio)
    bomb_payload = b"\x00" * (5 * 1024 * 1024)
    bomb_zip = _build_raw_zip(
        tmp_path / "ratio_bomb.zip",
        [
            ("manifest.json", _minimal_manifest_bytes(), None),
            ("theme_pack.json", json.dumps(_minimal_valid_theme_v1()).encode("utf-8"), None),
            ("assets/bomb.png", bomb_payload, None),
        ],
    )
    assert bomb_zip.stat().st_size < 32 * 1024  # tiny on disk, huge ratio

    target_dir = tmp_path / "out_bomb"
    with pytest.raises(BrandPackSecurityError, match="Decompression ratio"):
        import_brand_pack_zip(bomb_zip, target_dir)
    assert not target_dir.exists() or list(target_dir.iterdir()) == []


def test_spoofed_header_and_total_uncompressed_cap_enforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    incompressible_a = b"\x89PNG\r\n\x1a\n" + b"".join(
        hashlib.sha256(f"a-{i}".encode()).digest() for i in range(600)
    )
    incompressible_b = b"\x89PNG\r\n\x1a\n" + b"".join(
        hashlib.sha256(f"b-{i}".encode()).digest() for i in range(600)
    )
    incompressible_big = b"\x89PNG\r\n\x1a\n" + b"".join(
        hashlib.sha256(f"big-{i}".encode()).digest() for i in range(1500)
    )

    # 1. Spoofed low file_size header on a stream that actually yields > max_member_bytes
    class _SpoofedStreamZip:
        def open(self, _info: zipfile.ZipInfo, _mode: str = "r") -> io.BytesIO:
            return io.BytesIO(incompressible_big)

    spoof_info = zipfile.ZipInfo("assets/data.png")
    spoof_info.compress_type = zipfile.ZIP_DEFLATED
    spoof_info.file_size = 16  # spoofed tiny declared size
    spoof_info.compress_size = len(incompressible_big)
    with pytest.raises(BrandPackSecurityError, match="max uncompressed size"):
        validate_and_read_zip_member_bytes(
            _SpoofedStreamZip(),  # type: ignore[arg-type]
            spoof_info,
            max_member_bytes=32 * 1024,
            remaining_total_bytes=64 * 1024,
        )

    # 2. Spoofed compress_size == 0 with non-empty file_size rejected immediately
    spoof_zip = _build_raw_zip(
        tmp_path / "spoof_size.zip",
        [
            ("assets/data.png", incompressible_a, None),
        ],
    )
    with zipfile.ZipFile(spoof_zip, "r") as zf:
        info = zf.getinfo("assets/data.png")
        info.compress_size = 0
        with pytest.raises(BrandPackSecurityError, match="zip bomb rejected"):
            validate_and_read_zip_member_bytes(zf, info)

    # 3. Total uncompressed cap across multiple incompressible members
    total_cap_zip = _build_raw_zip(
        tmp_path / "total_cap.zip",
        [
            ("manifest.json", _minimal_manifest_bytes(), None),
            ("theme_pack.json", json.dumps(_minimal_valid_theme_v1()).encode("utf-8"), None),
            ("assets/a.png", incompressible_a, None),
            ("assets/b.png", incompressible_b, None),
        ],
    )
    monkeypatch.setattr(brand_pack_mod, "MAX_TOTAL_UNCOMPRESSED_BYTES", 24 * 1024)
    with pytest.raises(BrandPackSecurityError, match="total uncompressed size"):
        import_brand_pack_zip(total_cap_zip, tmp_path / "out_total_cap")


@pytest.mark.parametrize(
    "bad_svg",
    [
        b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>',
        b'<svg xmlns="http://www.w3.org/2000/svg"><rect onload="alert(1)"/></svg>',
        b'<svg xmlns="http://www.w3.org/2000/svg"><image href="https://evil.com/p.png"/></svg>',
        b'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">'
        b'<a xlink:href="javascript:alert(1)"><rect width="10" height="10"/></a></svg>',
        b'<svg xmlns="http://www.w3.org/2000/svg">'
        b'<image href="data:text/html,&lt;script&gt;alert(1)&lt;/script&gt;"/></svg>',
        b'<svg xmlns="http://www.w3.org/2000/svg"><image href="file:///etc/passwd"/></svg>',
        b'<svg xmlns="http://www.w3.org/2000/svg"><foreignObject><div/></foreignObject></svg>',
        b'<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
        b'<svg xmlns="http://www.w3.org/2000/svg"><text>&xxe;</text></svg>',
    ],
)
def test_malicious_svg_rejected_on_import_and_direct_validator(
    tmp_path: Path, bad_svg: bytes
) -> None:
    with pytest.raises(BrandPackSecurityError):
        validate_svg_bytes(bad_svg)

    svg_zip = _build_raw_zip(
        tmp_path / "evil_svg.zip",
        [
            (
                "manifest.json",
                _minimal_manifest_bytes(assets={"logo": "assets/logo.svg"}),
                None,
            ),
            ("theme_pack.json", json.dumps(_minimal_valid_theme_v1()).encode("utf-8"), None),
            ("assets/logo.svg", bad_svg, None),
        ],
    )
    target_dir = tmp_path / "out_svg"
    with pytest.raises(BrandPackSecurityError):
        import_brand_pack_zip(svg_zip, target_dir)
    assert not target_dir.exists() or list(target_dir.iterdir()) == []


def test_malicious_css_injection_inside_theme_pack_rejected(tmp_path: Path) -> None:
    evil_theme = _minimal_valid_theme_v1()
    evil_theme["palette"]["background"] = "url(https://evil.com/x)"
    css_zip = _build_raw_zip(
        tmp_path / "evil_css.zip",
        [
            ("manifest.json", _minimal_manifest_bytes(), None),
            ("theme_pack.json", json.dumps(evil_theme).encode("utf-8"), None),
        ],
    )
    target_dir = tmp_path / "out_css"
    with pytest.raises(BrandPackSecurityError, match="Unsafe CSS token"):
        import_brand_pack_zip(css_zip, target_dir)
    assert not target_dir.exists() or list(target_dir.iterdir()) == []
    _assert_no_leftover_stage_dirs(tmp_path)


def test_tampered_sha256_manifest_rejected(tmp_path: Path) -> None:
    theme_bytes = json.dumps(_minimal_valid_theme_v1()).encode("utf-8")
    tampered_zip = _build_raw_zip(
        tmp_path / "tampered_sha.zip",
        [
            (
                "manifest.json",
                _minimal_manifest_bytes(
                    sha256_manifest={"theme_pack.json": "0" * 64},
                ),
                None,
            ),
            ("theme_pack.json", theme_bytes, None),
        ],
    )
    target_dir = tmp_path / "out_sha"
    with pytest.raises(BrandPackSecurityError, match="SHA-256 integrity mismatch"):
        import_brand_pack_zip(tampered_zip, target_dir)
    assert not target_dir.exists() or list(target_dir.iterdir()) == []


def test_import_rejects_symlink_destination_pack_dir_inside_packs_root(tmp_path: Path) -> None:
    packs_dir = tmp_path / "packs"
    zip_b = tmp_path / "pack_b.zip"
    zip_a = tmp_path / "pack_a.zip"
    export_brand_pack_zip(
        zip_b,
        pack_id="pack_b",
        name="Pack B Original",
        version="1.0.0",
        theme_pack=_minimal_valid_theme_v1(),
    )
    export_brand_pack_zip(
        zip_a,
        pack_id="pack_a",
        name="Pack A Attacker",
        version="2.0.0",
        theme_pack=_minimal_valid_theme_v1(),
    )

    imp_b = import_brand_pack_zip(zip_b, packs_dir)
    pack_b_dir = Path(imp_b["pack_dir"])
    sentinel = pack_b_dir / "sentinel.txt"
    sentinel.write_text("must-stay-intact", encoding="utf-8")
    manifest_b_before = (pack_b_dir / BRAND_PACK_MANIFEST_FILENAME).read_bytes()

    # Symlink leaf packs/pack_a -> packs/pack_b (target is strictly INSIDE packs_dir!)
    pack_a_link = packs_dir / "pack_a"
    pack_a_link.symlink_to(pack_b_dir)

    with pytest.raises(BrandPackSecurityError, match="must not be a symlink"):
        import_brand_pack_zip(zip_a, packs_dir, overwrite=True)

    # pack_b and all its files must remain 100% untouched, symlink intact, zero leftovers
    assert pack_a_link.is_symlink()
    assert sentinel.read_text(encoding="utf-8") == "must-stay-intact"
    assert (pack_b_dir / BRAND_PACK_MANIFEST_FILENAME).read_bytes() == manifest_b_before
    _assert_no_leftover_stage_dirs(packs_dir.parent)

    # Symlink target_dir itself is also rejected
    sym_target = tmp_path / "packs_link"
    sym_target.symlink_to(packs_dir)
    with pytest.raises(BrandPackSecurityError, match="Target directory must not be a symlink"):
        import_brand_pack_zip(zip_a, sym_target, overwrite=True)


def test_export_stores_high_ratio_member_uncompressed_and_roundtrips_cleanly(
    tmp_path: Path,
) -> None:
    src_assets = tmp_path / "src_assets"
    src_assets.mkdir()
    padded_json_bytes = (b" " * 4095) + b"{}"
    assert len(padded_json_bytes) == 4097
    padded_json_file = src_assets / "padded.json"
    padded_json_file.write_bytes(padded_json_bytes)

    out_zip = tmp_path / "high_ratio_pack.zip"
    exp = export_brand_pack_zip(
        out_zip,
        pack_id="high_ratio_pack",
        name="High Ratio Pack",
        version="1.0.0",
        theme_pack=_minimal_valid_theme_v1(),
        assets={"padded": padded_json_file},
    )
    assert exp["ok"] is True

    with zipfile.ZipFile(out_zip, "r") as zf:
        padded_info = zf.getinfo("assets/padded.json")
        assert padded_info.compress_type == zipfile.ZIP_STORED
        assert padded_info.file_size == 4097
        assert padded_info.compress_size == 4097
        assert zf.getinfo("theme_pack.json").compress_type == zipfile.ZIP_DEFLATED

    target_dir = tmp_path / "installed"
    imp = import_brand_pack_zip(out_zip, target_dir)
    assert imp["ok"] is True
    assert imp["id"] == "high_ratio_pack"
    pack_dir = Path(imp["pack_dir"])
    extracted = (pack_dir / "assets" / "padded.json").read_bytes()
    assert extracted == padded_json_bytes
    assert (
        imp["sha256_manifest"]["assets/padded.json"]
        == hashlib.sha256(padded_json_bytes).hexdigest()
    )
    _assert_no_leftover_stage_dirs(target_dir.parent)


# ---------------------------------------------------------------------------
# 3. Hypothesis Property-Based Fuzz Tests
# ---------------------------------------------------------------------------

_HOSTILE_SEGMENTS = st.sampled_from(
    [
        "..",
        ".",
        "",
        "/",
        "\\",
        "C:",
        "D:\\",
        "assets",
        "etc",
        "passwd",
        "evil\x00name",
        "bad\nline",
        "bidi\u202epath",
        "نور",
        "foo",
    ]
)
_HOSTILE_EXTS = st.sampled_from(["", ".json", ".png", ".svg", ".html", ".sh", ".exe", ".zip"])


@settings(max_examples=50, deadline=None)
@given(
    segments=st.lists(_HOSTILE_SEGMENTS, min_size=1, max_size=5),
    sep=st.sampled_from(["/", "\\", "//"]),
    ext=_HOSTILE_EXTS,
    prefix=st.sampled_from(["", "/", "../", "C:\\", "assets/"]),
    random_tail=st.text(max_size=16),
)
def test_hypothesis_fuzz_hostile_entry_paths_never_escape_or_crash(
    segments: list[str],
    sep: str,
    ext: str,
    prefix: str,
    random_tail: str,
) -> None:
    candidate_name = f"{prefix}{sep.join(segments)}{random_tail}{ext}"
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        target_dir = base / "target"
        zip_path = base / "fuzz.zip"

        _build_raw_zip(
            zip_path,
            [
                ("manifest.json", _minimal_manifest_bytes(pack_id="fuzz_pack"), None),
                (
                    "theme_pack.json",
                    json.dumps(_minimal_valid_theme_v1()).encode("utf-8"),
                    None,
                ),
                (candidate_name, MINIMAL_PNG, None),
            ],
        )

        before_siblings = {p.name for p in base.iterdir()}
        try:
            result = import_brand_pack_zip(zip_path, target_dir)
        except (BrandPackSecurityError, BrandPackValidationError):
            # Must leave zero partial files and zero staging leftovers
            assert not target_dir.exists() or list(target_dir.iterdir()) == []
            _assert_no_leftover_stage_dirs(base)
            assert {p.name for p in base.iterdir()} == before_siblings
        else:
            # If accepted, every extracted file MUST reside strictly inside target_dir / fuzz_pack
            pack_root = Path(result["pack_dir"]).resolve()
            assert pack_root.is_relative_to(target_dir.resolve())
            for extracted in pack_root.rglob("*"):
                assert extracted.resolve().is_relative_to(pack_root)
            _assert_no_leftover_stage_dirs(base)
            after_siblings = {p.name for p in base.iterdir()}
            assert after_siblings - before_siblings <= {"target"}


@settings(max_examples=50, deadline=None)
@given(
    raw_bytes=st.one_of(
        st.binary(min_size=0, max_size=4096),
        st.builds(
            lambda prefix, body: b"PK\x03\x04" + prefix + body,
            st.binary(min_size=4, max_size=64),
            st.binary(min_size=0, max_size=512),
        ),
        st.builds(
            lambda corrupt_offset, xor_byte: _corrupt_valid_zip_bytes(corrupt_offset, xor_byte),
            st.integers(min_value=0, max_value=400),
            st.integers(min_value=1, max_value=255),
        ),
    )
)
def test_hypothesis_fuzz_random_and_corrupt_zip_bytes(raw_bytes: bytes) -> None:
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        zip_path = base / "corrupt.zip"
        target_dir = base / "target"
        zip_path.write_bytes(raw_bytes)

        with contextlib.suppress(BrandPackSecurityError, BrandPackValidationError):
            import_brand_pack_zip(zip_path, target_dir)

        _assert_no_leftover_stage_dirs(base)


def _corrupt_valid_zip_bytes(offset: int, xor_byte: int) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", _minimal_manifest_bytes())
        zf.writestr("theme_pack.json", json.dumps(_minimal_valid_theme_v1()).encode("utf-8"))
    data = bytearray(buf.getvalue())
    if data:
        idx = offset % len(data)
        data[idx] ^= xor_byte
        # Also test occasional truncated local header struct corruption
        if offset % 7 == 0 and len(data) > 30:
            struct.pack_into("<I", data, 18, 0x7FFFFFFF)
    return bytes(data)


# ---------------------------------------------------------------------------
# 4. Wave 2: validate_upload_bytes Magic-Byte & Extension Spoofing Guards
# ---------------------------------------------------------------------------
def test_wave2_brand_pack_rejects_spoofed_magic_bytes_and_extension_mismatch(
    tmp_path: Path,
) -> None:
    theme_bytes = json.dumps(_minimal_valid_theme_v1()).encode("utf-8")
    minimal_jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
    minimal_webp = b"RIFF\x18\x00\x00\x00WEBPVP8 \x0c\x00\x00\x00" + b"\x00" * 12

    # 1. HTML disguised as .png rejected with BrandPackSecurityError
    spoofed_png_zip = _build_raw_zip(
        tmp_path / "spoof_png.zip",
        [
            ("manifest.json", _minimal_manifest_bytes(assets={"badge": "assets/badge.png"}), None),
            ("theme_pack.json", theme_bytes, None),
            ("assets/badge.png", b"<html><script>alert(1)</script></html>", None),
        ],
    )
    with pytest.raises(BrandPackSecurityError):
        import_brand_pack_zip(spoofed_png_zip, tmp_path / "out_spoof_png")

    # 2. JPEG magic disguised as .png rejected due to declared-vs-detected mismatch
    mismatch_zip = _build_raw_zip(
        tmp_path / "mismatch.zip",
        [
            ("manifest.json", _minimal_manifest_bytes(assets={"badge": "assets/badge.png"}), None),
            ("theme_pack.json", theme_bytes, None),
            ("assets/badge.png", minimal_jpeg, None),
        ],
    )
    with pytest.raises(BrandPackSecurityError, match="magic bytes"):
        import_brand_pack_zip(mismatch_zip, tmp_path / "out_mismatch")

    # 3. Valid .jpeg (mapped to jpg) and .webp accepted cleanly
    valid_media_zip = _build_raw_zip(
        tmp_path / "valid_media.zip",
        [
            (
                "manifest.json",
                _minimal_manifest_bytes(
                    pack_id="valid_media_pack",
                    assets={"photo": "assets/photo.jpeg", "sticker": "assets/sticker.webp"},
                ),
                None,
            ),
            ("theme_pack.json", theme_bytes, None),
            ("assets/photo.jpeg", minimal_jpeg, None),
            ("assets/sticker.webp", minimal_webp, None),
        ],
    )
    imp = import_brand_pack_zip(valid_media_zip, tmp_path / "out_valid_media")
    assert imp["ok"] is True
    assert imp["asset_count"] == 2

    # 4. Inline CSS url() inside SVG rejected via centralized validate_upload_bytes
    css_svg = (
        b'<svg xmlns="http://www.w3.org/2000/svg">'
        b'<rect width="10" height="10" style="background:url(https://evil.com/x)"/></svg>'
    )
    with pytest.raises(BrandPackSecurityError):
        validate_svg_bytes(css_svg)

    # 5. export_brand_pack_zip also rejects spoofed PNG asset bytes
    fake_png_file = tmp_path / "fake.png"
    fake_png_file.write_bytes(b"not-a-real-png-payload")
    with pytest.raises(BrandPackSecurityError):
        export_brand_pack_zip(
            tmp_path / "bad_export.zip",
            pack_id="bad_exp",
            name="Bad Export",
            theme_pack=_minimal_valid_theme_v1(),
            assets={"fake": fake_png_file},
        )


def test_brand_pack_svg_xml_prolog_comments_and_ns_prefix(tmp_path: Path) -> None:
    comment_svg = b'<!-- logo --><svg xmlns="http://www.w3.org/2000/svg"><rect/></svg>'
    ns_svg = b'<s:svg xmlns:s="http://www.w3.org/2000/svg"><s:rect/></s:svg>'
    prolog_ns_svg = (
        b'<?xml version="1.0" encoding="UTF-8"?><!-- brand -->'
        b'<s:svg xmlns:s="http://www.w3.org/2000/svg"><s:rect width="12" height="12"/></s:svg>'
    )
    comment_xss_svg = (
        b'<!-- ok --><svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'
    )

    validate_svg_bytes(comment_svg)
    validate_svg_bytes(ns_svg)
    validate_svg_bytes(prolog_ns_svg)
    with pytest.raises(BrandPackSecurityError):
        validate_svg_bytes(comment_xss_svg)

    theme_bytes = json.dumps(_minimal_valid_theme_v1()).encode("utf-8")
    valid_zip = _build_raw_zip(
        tmp_path / "prolog_svg_pack.zip",
        [
            (
                "manifest.json",
                _minimal_manifest_bytes(
                    pack_id="prolog_svg_pack",
                    assets={
                        "logo": "assets/logo.svg",
                        "badge": "assets/badge.svg",
                        "mark": "assets/mark.svg",
                    },
                ),
                None,
            ),
            ("theme_pack.json", theme_bytes, None),
            ("assets/logo.svg", comment_svg, None),
            ("assets/badge.svg", ns_svg, None),
            ("assets/mark.svg", prolog_ns_svg, None),
        ],
    )
    imp = import_brand_pack_zip(valid_zip, tmp_path / "out_prolog_svg")
    assert imp["ok"] is True
    assert imp["asset_count"] == 3

    evil_zip = _build_raw_zip(
        tmp_path / "comment_xss_svg.zip",
        [
            (
                "manifest.json",
                _minimal_manifest_bytes(assets={"logo": "assets/logo.svg"}),
                None,
            ),
            ("theme_pack.json", theme_bytes, None),
            ("assets/logo.svg", comment_xss_svg, None),
        ],
    )
    with pytest.raises(BrandPackSecurityError):
        import_brand_pack_zip(evil_zip, tmp_path / "out_comment_xss")


def test_export_normalized_theme_dict_preserves_render_profile_and_optional_beat_duration(
    tmp_path: Path,
) -> None:
    """PR #48 Round 1 #6: normalized dict export keeps render_profile & optional beat duration."""
    norm_cutaway = load_theme_pack("cutaway", config_dir=CONFIG_DIR)
    assert "default_beat_duration_ms" not in norm_cutaway

    zip_no_dur = tmp_path / "norm_cutaway.zip"
    export_brand_pack_zip(
        zip_no_dur,
        pack_id="norm_cutaway_pack",
        name="Normalized Cutaway",
        theme_pack=norm_cutaway,
    )
    with zipfile.ZipFile(zip_no_dur, "r") as zf:
        exported_no_dur = json.loads(zf.read("theme_pack.json").decode("utf-8"))
    assert exported_no_dur["render_profile"]["caption_mode"] == "ass_rtl"
    assert exported_no_dur["render_profile"]["parity_check"] is True
    assert "default_beat_duration_ms" not in exported_no_dur
    assert exported_no_dur["semantic"]["bg"]["$value"]["colorSpace"] == "srgb"
    assert exported_no_dur["semantic"]["radius_md"]["$value"]["unit"] == "px"

    norm_with_dur = dict(norm_cutaway, default_beat_duration_ms=1800)
    zip_with_dur = tmp_path / "norm_cutaway_dur.zip"
    export_brand_pack_zip(
        zip_with_dur,
        pack_id="norm_cutaway_dur_pack",
        name="Normalized Cutaway With Pacing",
        theme_pack=norm_with_dur,
    )
    with zipfile.ZipFile(zip_with_dur, "r") as zf:
        exported_with_dur = json.loads(zf.read("theme_pack.json").decode("utf-8"))
    assert exported_with_dur["default_beat_duration_ms"] == 1800
    assert exported_with_dur["render_profile"]["caption_mode"] == "ass_rtl"
    reloaded = validate_theme_pack(exported_with_dur)
    assert reloaded["default_beat_duration_ms"] == 1800
    assert reloaded["render_profile"]["parity_check"] is True


def test_pr48_r2_brand_pack_zip_preserves_prop_scene_routes_priority_order(
    tmp_path: Path,
) -> None:
    """PR #48 Round 2: ZIP export+import preserves prop_scene_routes evaluation priority order."""
    from persiancraft.core.capsules import GenreCapsuleV1
    from persiancraft.core.themes import RenderProfileSpec

    theme = _minimal_valid_theme_v1()
    theme["id"] = "priority_routes_theme"
    # 'split_compare' precedes 'kinetic_typo' alphabetically AFTER 'kinetic_typo' ->
    # sort_keys=True would flip priority and make kinetic_typo win on 'headline'!
    theme["render_profile"] = {
        "default_visual_mode": "vector_motion",
        "default_scene_type": "kinetic_typo",
        "prop_scene_routes": {
            "split_compare": ["headline", "slot_a"],
            "kinetic_typo": ["headline"],
        },
        "caption_mode": "dom_rtl",
        "parity_check": False,
        "character_continuity": False,
        "default_overlay_ids": ["system_rtl_captions"],
    }
    capsule = GenreCapsuleV1(
        id="priority_routes_cap",
        name="Priority Routes Capsule",
        description="Tests prop_scene_routes insertion order preservation in ZIP roundtrip.",
        default_style_pack_id="priority_routes_theme",
        default_tone_id="conversational_tehrani",
        default_scene_type="kinetic_typo",
        recommended_scene_types=["split_compare", "kinetic_typo"],
        render_profile=RenderProfileSpec(
            default_visual_mode="vector_motion",
            default_scene_type="kinetic_typo",
            prop_scene_routes={
                "split_compare": ["headline"],
                "kinetic_typo": ["headline"],
            },
        ),
    )

    out_zip = tmp_path / "priority_routes.zip"
    exp = export_brand_pack_zip(
        out_zip,
        pack_id="priority_routes_pack",
        name="Priority Routes Pack",
        theme_pack=theme,
        genre_capsule=capsule,
    )
    assert exp["ok"] is True

    # Non-route keys stay deterministically sorted while prop_scene_routes preserves priority
    with zipfile.ZipFile(out_zip, "r") as zf:
        raw_theme_json = json.loads(zf.read("theme_pack.json").decode("utf-8"))
        raw_cap_json = json.loads(zf.read("genre_capsule.json").decode("utf-8"))
    assert list(raw_theme_json.keys()) == sorted(raw_theme_json.keys())
    assert list(raw_theme_json["render_profile"]["prop_scene_routes"].keys()) == [
        "split_compare",
        "kinetic_typo",
    ]
    assert list(raw_cap_json["render_profile"]["prop_scene_routes"].keys()) == [
        "split_compare",
        "kinetic_typo",
    ]

    # Full import + validation + route resolution keeps split_compare winning on 'headline'
    installed_dir = tmp_path / "installed_priority"
    imp = import_brand_pack_zip(out_zip, installed_dir)
    assert imp["ok"] is True
    pack_dir = Path(imp["pack_dir"])
    imported_theme = validate_theme_pack(
        json.loads((pack_dir / "theme_pack.json").read_text(encoding="utf-8"))
    )
    imported_rp = RenderProfileSpec.model_validate(imported_theme["render_profile"])
    assert list(imported_rp.prop_scene_routes.keys()) == ["split_compare", "kinetic_typo"]
    assert imported_rp.resolve_scene_for_props({"headline": "تیتر مقایسه"}) == "split_compare"

    imported_cap = GenreCapsuleV1.model_validate(
        json.loads((pack_dir / "genre_capsule.json").read_text(encoding="utf-8"))
    )
    assert list(imported_cap.render_profile.prop_scene_routes.keys()) == [
        "split_compare",
        "kinetic_typo",
    ]
    assert (
        imported_cap.render_profile.resolve_scene_for_props({"headline": "تیتر مقایسه"})
        == "split_compare"
    )


