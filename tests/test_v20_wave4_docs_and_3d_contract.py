"""Zero-drift contract tests for PersianCraft v2.0 Wave 4 docs and Offline 3D plate lane."""

from __future__ import annotations

import hashlib
import json
import re
import struct
import tomllib
import zlib
from pathlib import Path

import pytest

from persiancraft.core.capsules import REGISTERED_SCENE_TYPES, list_genre_capsules
from persiancraft.core.themes import list_theme_packs
from persiancraft.mcp_server import TOOL_NAMES
from persiancraft.providers.director.adapters import MarkdownVideoDirector
from persiancraft.providers.media.adapters import UserUploadMediaProvider
from persiancraft.workers.onnx_matting import (
    MAX_IMAGE_DIMENSION,
    probe_still_image_dimensions,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
README_PATH = REPO_ROOT / "README.md"
GUIDE_3D_PATH = REPO_ROOT / "docs" / "OFFLINE_3D_BLENDER_WORKFLOW.md"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
RENDER_SERVICE_PATH = REPO_ROOT / "deploy" / "persiancraft-render@.service"

EXPECTED_V20_WAVE4_SCENE_TYPES: frozenset[str] = frozenset(
    {
        "blueprint_puppet",
        "kinetic_typo",
        "photo_kenburns",
        "split_compare",
        "data_kpi_chart",
        "whiteboard_stroke",
        "depth_cutout",
        "code_walkthrough",
        "comic_drama",
        "product_showcase",
    }
)


def _make_synthetic_rgba_png(width: int = 128, height: int = 128) -> bytes:
    """Create a minimal valid 8-bit RGBA PNG (straight alpha) using stdlib only."""

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    signature = b"\x89PNG\r\n\x1a\n"
    # color_type=6 (RGBA), bit_depth=8, compression=0, filter=0, interlace=0
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    # Single RGBA pixel pattern: cyan hero subject with semi-transparent edge
    row = b"\x00" + (b"\x38\xbd\xf8\xff" * width)
    idat = zlib.compress(row * height, level=6)
    return signature + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _extract_first_fenced_block(markdown_text: str, language: str) -> str:
    """Extract the first fenced code block for a given language tag."""
    pattern = re.compile(rf"```{re.escape(language)}\n(.*?)\n```", re.DOTALL)
    match = pattern.search(markdown_text)
    assert match is not None, f"Missing ```{language} fenced code block in document"
    return match.group(1)


# ---------------------------------------------------------------------------
# A. Offline 3D Blender Workstation Guide Contract
# ---------------------------------------------------------------------------


def test_offline_3d_guide_exists_and_enforces_zero_trust_and_license_quarantine() -> None:
    assert GUIDE_3D_PATH.is_file(), f"Missing guide: {GUIDE_3D_PATH}"
    guide_text = GUIDE_3D_PATH.read_text(encoding="utf-8")
    render_unit_text = RENDER_SERVICE_PATH.read_text(encoding="utf-8")

    # Approved Apache-2.0 offline control plane
    assert "EL4CTEO/rust-blender-mcp" in guide_text
    assert "Apache-2.0" in guide_text

    # Explicit license quarantine (copyleft, non-commercial, unlicensed)
    assert "ahujasid/mcp-for-blender" in guide_text
    assert "GPL-3.0" in guide_text
    assert "QUARANTINED" in guide_text
    for quarantined in (
        "wrong-nebula/sculta",
        "ArcReel",
        "bria-rmbg-2.0",
        "Ultralight-Digital-Human",
    ):
        assert quarantined in guide_text, f"Guide must quarantine {quarantined!r}"

    # Zero-Trust systemd invariants aligned with deploy/persiancraft-render@.service (4gb_safe)
    assert "PrivateNetwork=yes" in render_unit_text
    assert "MemoryMax=2.3G" in render_unit_text
    assert "PrivateNetwork=yes" in guide_text
    assert "MemoryMax=2.3G" in guide_text

    # Color space & dimension ceilings aligned with live code
    assert "Rec. 709" in guide_text
    assert "bt709" in guide_text
    assert f"<= {MAX_IMAGE_DIMENSION}" in guide_text or f"{MAX_IMAGE_DIMENSION}x" in guide_text

    # Airgap Mermaid architecture diagram present
    mermaid_block = _extract_first_fenced_block(guide_text, "mermaid")
    assert "EL4CTEO/rust-blender-mcp" in mermaid_block
    assert "PrivateNetwork=yes" in mermaid_block


def test_offline_3d_guide_video_md_example_parses_cleanly() -> None:
    guide_text = GUIDE_3D_PATH.read_text(encoding="utf-8")
    video_md = _extract_first_fenced_block(guide_text, "markdown")

    director = MarkdownVideoDirector()
    spec = director.parse_video_md(video_md, config_dir=REPO_ROOT / "config")

    assert spec.project_meta.aspect_ratio == "4:5"
    assert spec.extensions.get("require_hero_approval") is True
    scene_types = [beat.scene_type for beat in spec.beats]
    assert "product_showcase" in scene_types
    assert "depth_cutout" in scene_types
    assert any("uploads/watch_hero_3d.png" in beat.asset_refs for beat in spec.beats)


# ---------------------------------------------------------------------------
# B. README.md Zero-Drift Contract Against Live Codebase
# ---------------------------------------------------------------------------


def test_readme_documents_all_mcp_tools_and_pyproject_entrypoints() -> None:
    readme_text = README_PATH.read_text(encoding="utf-8")
    pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))

    # Verify exact 7 core deps and optional fastmcp extra in pyproject.toml
    core_deps = pyproject["project"]["dependencies"]
    assert len(core_deps) == 7
    assert all("fastmcp" not in dep.lower() for dep in core_deps)

    mcp_deps = pyproject["project"]["optional-dependencies"]["mcp"]
    assert any("fastmcp>=4.2.9" in dep for dep in mcp_deps)

    scripts = pyproject["project"]["scripts"]
    assert "persiancraft" in scripts
    assert "persiancraft-mcp" in scripts

    assert "persiancraft-mcp" in readme_text
    assert "fastmcp>=4.2.9" in readme_text

    # Every single MCP tool name from live TOOL_NAMES must be documented
    assert len(TOOL_NAMES) == 10
    for tool_name in TOOL_NAMES:
        assert tool_name in readme_text, f"MCP tool {tool_name!r} missing from README.md"


def test_readme_documents_all_genre_capsules_and_style_packs() -> None:
    readme_text = README_PATH.read_text(encoding="utf-8")

    # Dynamic check against config/genre_capsules/*.json (6 capsules)
    capsule_files = sorted((REPO_ROOT / "config" / "genre_capsules").glob("*.json"))
    assert len(capsule_files) == 6
    disk_capsule_ids = {json.loads(p.read_text(encoding="utf-8"))["id"] for p in capsule_files}
    loaded_capsule_ids = {item["id"] for item in list_genre_capsules(REPO_ROOT / "config")}
    assert disk_capsule_ids == loaded_capsule_ids
    for capsule_id in sorted(disk_capsule_ids):
        assert capsule_id in readme_text, f"Genre capsule {capsule_id!r} missing from README.md"

    # Dynamic check against config/style_packs/*.json (9 style packs)
    style_files = sorted((REPO_ROOT / "config" / "style_packs").glob("*.json"))
    assert len(style_files) == 9
    disk_style_ids = {json.loads(p.read_text(encoding="utf-8"))["id"] for p in style_files}
    loaded_style_ids = {item["id"] for item in list_theme_packs(REPO_ROOT / "config")}
    assert disk_style_ids == loaded_style_ids
    for style_id in sorted(disk_style_ids):
        assert style_id in readme_text, f"Style pack {style_id!r} missing from README.md"


def test_readme_documents_all_scene_types_and_valid_doc_links() -> None:
    readme_text = README_PATH.read_text(encoding="utf-8")

    # Every currently registered scene type + all 10 Wave-4 scene types must be documented
    required_scenes = set(REGISTERED_SCENE_TYPES) | set(EXPECTED_V20_WAVE4_SCENE_TYPES)
    for scene_type in sorted(required_scenes):
        assert scene_type in readme_text, f"Scene type {scene_type!r} missing from README.md"

    # Link to Offline 3D Blender guide exists in README and resolves to a real file
    assert "docs/OFFLINE_3D_BLENDER_WORKFLOW.md" in readme_text
    assert (REPO_ROOT / "docs/OFFLINE_3D_BLENDER_WORKFLOW.md").is_file()

    # Every relative markdown link to docs/ or deploy/ in README resolves on disk
    rel_links = re.findall(r"\]\(((?:docs|deploy)/[^)#\s]+)\)", readme_text)
    assert "docs/OFFLINE_3D_BLENDER_WORKFLOW.md" in rel_links
    for rel_target in rel_links:
        assert (REPO_ROOT / rel_target).is_file(), f"Broken README link: {rel_target}"

    # README states hero approval, 4gb_safe defaults, and 6gb_studio drop-ins
    assert "require_hero_approval=True" in readme_text
    assert "systemctl edit persiancraft-render@.service" in readme_text
    assert "MemoryMax=2.3G" in readme_text
    assert "MemoryMax=3.2G" in readme_text


def test_docs_do_not_advertise_removed_opentimeline_export() -> None:
    readme_text = README_PATH.read_text(encoding="utf-8")
    guide_text = GUIDE_3D_PATH.read_text(encoding="utf-8")
    for label, text in (("README.md", readme_text), ("OFFLINE_3D_BLENDER_WORKFLOW.md", guide_text)):
        lower = text.lower()
        assert "opentimelineexportprovider" not in lower, f"Stale OpenTimeline ref in {label}"
        assert ".otio" not in lower, f"Stale .otio ref in {label}"
        assert ".fcpxml" not in lower, f"Stale .fcpxml ref in {label}"
    assert "MultiPlatformExportProvider" in readme_text
    assert "export_nle_and_platforms" in readme_text


# ---------------------------------------------------------------------------
# C. End-to-End Offline 3D Plate Ingestion Contract (UserUploadMediaProvider)
# ---------------------------------------------------------------------------


def test_offline_3d_rgba_png_plate_ingestion_contract(tmp_path: Path) -> None:
    png_bytes = _make_synthetic_rgba_png(128, 128)
    plate_path = tmp_path / "blender_hero_plate.png"
    plate_path.write_bytes(png_bytes)

    dims = probe_still_image_dimensions(plate_path.read_bytes())
    assert dims == (128, 128)
    assert dims[0] <= MAX_IMAGE_DIMENSION and dims[1] <= MAX_IMAGE_DIMENSION

    sha256_hex = hashlib.sha256(png_bytes).hexdigest()
    provider = UserUploadMediaProvider()
    accepted = provider.validate_asset(
        "uploads/blender_hero_plate.png",
        {
            "size_bytes": len(png_bytes),
            "sha256": sha256_hex,
            "color_space": "bt709",
        },
    )
    assert accepted["valid"] is True
    assert accepted["errors"] == []
    assert accepted["provider_id"] == "user_upload"


@pytest.mark.parametrize(
    "unsafe_ref",
    [
        "../blender_plate.png",
        "uploads/../../etc/passwd.png",
        "/var/lib/persiancraft/assets/blender_plate.png",
        r"uploads\blender_plate.png",
        "file:///tmp/blender_plate.png",
        "https://100.64.0.5/blender_plate.png",
    ],
)
def test_offline_3d_plate_rejects_traversal_and_unsafe_paths(unsafe_ref: str) -> None:
    provider = UserUploadMediaProvider()
    result = provider.validate_asset(unsafe_ref, {"size_bytes": 1024})
    assert result["valid"] is False
    assert "unsafe_or_empty_asset_ref" in result["errors"]


@pytest.mark.parametrize(
    "disallowed_ref",
    [
        "uploads/scene.blend",
        "uploads/payload.exe",
        "uploads/hook.py",
        "uploads/render.sh",
        "uploads/turntable.webm",
    ],
)
def test_offline_3d_plate_rejects_disallowed_extensions(disallowed_ref: str) -> None:
    provider = UserUploadMediaProvider()
    result = provider.validate_asset(disallowed_ref, {"size_bytes": 1024})
    assert result["valid"] is False
    assert any(err.startswith("unsupported_extension:") for err in result["errors"])


def test_offline_3d_plate_rejects_oversized_upload() -> None:
    provider = UserUploadMediaProvider()
    over_limit_bytes = 51 * 1024 * 1024
    result = provider.validate_asset(
        "uploads/huge_blender_plate.png",
        {"size_bytes": over_limit_bytes},
    )
    assert result["valid"] is False
    assert "file_too_large" in result["errors"]
