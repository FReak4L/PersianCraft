"""Agent-surface contract: safe defaults, actionable errors, tested docs any model can follow."""

from __future__ import annotations

import inspect
import re
from pathlib import Path
from typing import Any, get_type_hints

import pytest

from persiancraft.core.agent_hints import ERROR_HINTS
from persiancraft.core.capsules import list_genre_capsules
from persiancraft.core.container import build_container
from persiancraft.core.domain import AudioBlockSpec, PluginKind
from persiancraft.core.security import hash_password
from persiancraft.core.settings import Settings
from persiancraft.mcp_server import (
    AGENT_DOC_RESOURCES,
    AGENT_WORKFLOW_INSTRUCTIONS,
    TOOL_NAMES,
    PersianCraftMcpToolset,
    create_fastmcp_server,
    load_agent_doc,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_TOOLS = (
    "catalog_list",
    "project_create_or_update",
    "project_lint",
    "preview_contact_sheet",
    "estimate_credits",
    "approve_and_render",
)
_EXAMPLE_RE = re.compile(r"```video-md\n(.*?)```", re.DOTALL)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        env="test",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        runtime_profile="6gb_studio",
        split_render_worker=False,
        auth_disabled_in_tests=True,
        admin_username="admin",
        admin_password_hash=hash_password("TestPass!2026"),
        session_secret="test-session-secret-0123456789abcdef",
        min_free_disk_gib=0.01,
        min_free_ram_mib=1,
    )


def _fake_synth(calls: list[int]) -> Any:
    def _synth(block: AudioBlockSpec) -> dict[str, Any]:
        calls.append(block.block_index)
        return {
            "audio_bytes": b"fLaC\x00\x00\x00\x22" + f"blk-{block.block_index}".encode(),
            "alignment": {
                "characters": list("تست"),
                "character_start_times_seconds": [0.0, 0.1, 0.2],
                "character_end_times_seconds": [0.1, 0.2, 0.3],
            },
            "ext": "flac",
        }

    return _synth


def _examples() -> dict[str, str]:
    """Map capsule id -> example VIDEO.md taken from the packaged agent guide."""
    doc = load_agent_doc("video_md.md")
    found: dict[str, str] = {}
    for block in _EXAMPLE_RE.findall(doc):
        match = re.search(r"^capsule:\s*(\S+)", block, re.MULTILINE)
        assert match is not None, "every example must declare its capsule"
        found[match.group(1)] = block
    return found


def _mock_previews(container: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    render_plugin: Any = container.registry.resolve(PluginKind.RENDER)

    def _mock_preview(_bundle: dict[str, Any], output_path: Path, **kwargs: Any) -> dict[str, Any]:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"\xff\xd8\xff\xe0mock-jpg")
        return {
            "output_path": str(output_path),
            "images": [str(output_path)],
            "bytes": output_path.stat().st_size,
            "preview_frames": list(kwargs.get("preview_frames") or []),
            "contact_sheet": kwargs.get("contact_sheet"),
            "elapsed_ms": 1,
        }

    monkeypatch.setattr(render_plugin, "execute_preview_frames", _mock_preview)


# ---------------------------------------------------------------------------
# Defaults & schema
# ---------------------------------------------------------------------------


def test_spend_and_approval_defaults_are_safe(tmp_path: Path) -> None:
    toolset = PersianCraftMcpToolset(build_container(_settings(tmp_path)))
    try:
        approve = inspect.signature(toolset.approve_and_render).parameters
        assert approve["approve_hero"].default is False
        assert approve["expected_max_credits"].default == 0
        multi = inspect.signature(toolset.render_multi_aspect).parameters
        assert multi["hero_approved"].default is False
        assert multi["expected_max_credits"].default == 0
    finally:
        toolset.container.db.close_all()


def test_every_tool_documents_args_and_returns(tmp_path: Path) -> None:
    toolset = PersianCraftMcpToolset(build_container(_settings(tmp_path)))
    try:
        for name in TOOL_NAMES:
            method = getattr(toolset, name)
            doc = inspect.getdoc(method) or ""
            assert "Returns:" in doc, f"{name} docstring lacks Returns"
            params = [p for p in inspect.signature(method).parameters if p != "self"]
            if params:
                assert "Args:" in doc, f"{name} docstring lacks Args"
                for param in params:
                    assert param in doc, f"{name} docstring does not mention {param}"
    finally:
        toolset.container.db.close_all()


def test_bounded_parameters_expose_limits_in_annotations(tmp_path: Path) -> None:
    toolset = PersianCraftMcpToolset(build_container(_settings(tmp_path)))
    try:
        sheet = get_type_hints(toolset.preview_contact_sheet, include_extras=True)
        assert "le=6" in repr(sheet["cols"])
        assert "le=100" in repr(sheet["jpeg_quality"])
        assert "'jpeg', 'png'" in repr(sheet["frame_format"])
        approve = get_type_hints(toolset.approve_and_render, include_extras=True)
        assert "gt=0.0" in repr(approve["promo_mult"]) and "le=2.0" in repr(approve["promo_mult"])
        assert "ge=0" in repr(approve["expected_max_credits"])
    finally:
        toolset.container.db.close_all()


# ---------------------------------------------------------------------------
# Actionable errors
# ---------------------------------------------------------------------------


def test_error_hints_are_attached_and_specific(tmp_path: Path) -> None:
    toolset = PersianCraftMcpToolset(build_container(_settings(tmp_path)))
    try:
        budget = toolset._error_response(
            "expected_max_credits_exceeded", "too high", details={"credits_estimated": 42}
        )
        assert "expected_max_credits=42" in budget["error"]["details"]["hint"]
        for code in ERROR_HINTS:
            assert toolset._error_response(code, "x")["error"]["details"]["hint"]
        unknown = toolset._error_response("some_other_code", "x")
        assert "hint" not in unknown["error"]["details"]
        explicit = toolset._error_response("linter_failed", "x", details={"hint": "custom"})
        assert explicit["error"]["details"]["hint"] == "custom"
    finally:
        toolset.container.db.close_all()


# ---------------------------------------------------------------------------
# Approval gate & honest success
# ---------------------------------------------------------------------------


async def test_approval_requires_studio_contact_sheet_and_never_spends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    container = build_container(_settings(tmp_path))
    synth_calls: list[int] = []
    toolset = PersianCraftMcpToolset(container, synthesizer=_fake_synth(synth_calls))
    _mock_previews(container, monkeypatch)
    try:
        created = await toolset.project_create_or_update(
            video_md=_examples()["persian_explainer"], project_id="agent_gate"
        )
        assert created["ok"] is True

        missing = await toolset.approve_and_render(
            "agent_gate", approve_hero=True, expected_max_credits=500
        )
        assert missing["ok"] is False
        assert missing["error"]["code"] == "contact_sheet_required"
        assert missing["error"]["status_code"] == 412
        assert "preview_contact_sheet" in missing["error"]["details"]["hint"]

        outside = tmp_path / "not_from_studio.jpg"
        outside.write_bytes(b"\xff\xd8")
        foreign = await toolset.approve_and_render(
            "agent_gate",
            approve_hero=True,
            contact_sheet_path=str(outside),
            expected_max_credits=500,
        )
        assert foreign["error"]["code"] == "contact_sheet_required"

        # Contact-sheet guard rejects empty image files and non-image suffixes inside studio roots
        studio_renders = container.settings.resolved_data_dir() / "renders" / "agent_gate"
        studio_renders.mkdir(parents=True, exist_ok=True)
        empty_sheet = studio_renders / "empty.jpg"
        empty_sheet.write_bytes(b"")
        res_empty = await toolset.approve_and_render(
            "agent_gate",
            approve_hero=True,
            contact_sheet_path=str(empty_sheet),
            expected_max_credits=500,
        )
        assert res_empty["error"]["code"] == "contact_sheet_required"

        bad_suffix = studio_renders / "not_an_image.json"
        bad_suffix.write_text('{"x": 1}', encoding="utf-8")
        res_suffix = await toolset.approve_and_render(
            "agent_gate",
            approve_hero=True,
            contact_sheet_path=str(bad_suffix),
            expected_max_credits=500,
        )
        assert res_suffix["error"]["code"] == "contact_sheet_required"

        assert synth_calls == []
        assert container.ledger.daily_spent_or_reserved() == 0

        default_call = await toolset.approve_and_render("agent_gate", expected_max_credits=500)
        assert default_call["error"]["code"] == "hero_approval_required"
        assert "approve_hero=true" in default_call["error"]["details"]["hint"]
    finally:
        await container.aclose()


async def test_exported_bundle_without_mp4_is_not_video_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    container = build_container(_settings(tmp_path))
    synth_calls: list[int] = []
    toolset = PersianCraftMcpToolset(container, synthesizer=_fake_synth(synth_calls))
    _mock_previews(container, monkeypatch)
    try:
        await toolset.project_create_or_update(
            video_md=_examples()["persian_explainer"], project_id="agent_honest"
        )
        sheet = await toolset.preview_contact_sheet("agent_honest")
        assert sheet["ok"] is True
        res = await toolset.approve_and_render(
            "agent_honest",
            approve_hero=True,
            contact_sheet_path=sheet["contact_sheet_path"],
            expected_max_credits=5000,
        )
        assert res["ok"] is True
        assert res["video_ready"] is False
        assert "execute_render=true" in res["next_action"]

        multi = await toolset.render_multi_aspect(
            "agent_honest", aspect_ratios=["9:16"], expected_max_credits=0
        )
        assert multi["ok"] is True
        assert multi["all_videos_ready"] is False
        assert multi["runs"][0]["video_ready"] is False
    finally:
        await container.aclose()


# ---------------------------------------------------------------------------
# Docs, examples & FastMCP wiring
# ---------------------------------------------------------------------------


async def test_every_capsule_has_an_example_that_parses_and_lints_clean(tmp_path: Path) -> None:
    container = build_container(_settings(tmp_path))
    toolset = PersianCraftMcpToolset(container)
    try:
        examples = _examples()
        capsule_ids = {c["id"] for c in list_genre_capsules(Path(REPO_ROOT / "config"))}
        assert set(examples) == capsule_ids
        for capsule_id, video_md in examples.items():
            assert "\u064a" not in video_md and "\u0643" not in video_md
            assert re.search(r"^id:\s*[A-Za-z0-9_-]+$", video_md, re.MULTILINE), capsule_id
            created = await toolset.project_create_or_update(
                video_md=video_md, project_id=f"example_{capsule_id}"
            )
            assert created["ok"] is True, created
            assert created["genre_capsule_id"] == capsule_id
            linted = await toolset.project_lint(f"example_{capsule_id}")
            assert linted["ok"] is True
            errors = [i for i in linted["qa_report"]["issues"] if i["severity"] == "ERROR"]
            assert errors == [], (capsule_id, errors)
    finally:
        await container.aclose()


def test_fastmcp_gets_instructions_and_doc_resources(tmp_path: Path) -> None:
    toolset = PersianCraftMcpToolset(build_container(_settings(tmp_path)))

    class _RichStub:
        def __init__(self, name: str, instructions: str | None = None) -> None:
            self.name = name
            self.instructions = instructions
            self.tools: dict[str, Any] = {}
            self.resources: dict[str, Any] = {}

        def tool(self, *, name: str) -> Any:
            def _decorator(fn: Any) -> Any:
                self.tools[name] = fn
                return fn

            return _decorator

        def resource(self, uri: str) -> Any:
            def _decorator(fn: Any) -> Any:
                self.resources[uri] = fn
                return fn

            return _decorator

    try:
        server = create_fastmcp_server(toolset, fastmcp_cls=_RichStub)
        assert server.instructions == AGENT_WORKFLOW_INSTRUCTIONS
        assert tuple(server.tools) == TOOL_NAMES
        assert set(server.resources) == set(AGENT_DOC_RESOURCES)
        for reader in server.resources.values():
            assert reader().strip()
        for tool in WORKFLOW_TOOLS:
            assert tool in AGENT_WORKFLOW_INSTRUCTIONS
        with pytest.raises(ValueError, match="Unknown agent doc"):
            load_agent_doc("../../etc/passwd")
    finally:
        toolset.container.db.close_all()


def test_agents_md_documents_the_golden_workflow() -> None:
    agents_md = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    workflow = load_agent_doc("agent_workflow.md")
    for tool in WORKFLOW_TOOLS:
        assert tool in agents_md
        assert tool in workflow
    assert "video_ready" in agents_md and "video_ready" in workflow


def test_claude_skill_package_layout_is_valid() -> None:
    """Verify Architect Skill directory layout, compact SKILL.md, and reference files."""
    skill_md = REPO_ROOT / ".claude" / "skills" / "persiancraft-architect" / "SKILL.md"
    assert skill_md.is_file()
    skill_lines = skill_md.read_text(encoding="utf-8").splitlines()
    assert len(skill_lines) <= 150
    refs_dir = skill_md.parent / "references"
    for ref in (
        "invariants.md",
        "provider-contracts.md",
        "blender-and-captions.md",
        "coderabbit-regression-matrix.md",
    ):
        assert (refs_dir / ref).is_file(), f"Missing reference {ref}"


@pytest.mark.parametrize(
    ("code", "status", "expected_exit"),
    [
        ("preflight_rejected", 409, 3),
        ("expected_max_credits_exceeded", 409, 3),
        ("linter_failed", 422, 2),
        ("qa_critic_failed", 422, 4),
        ("media_qa_failed", 422, 4),
        ("live_render_failed", 500, 4),
    ],
)
def test_cli_render_exit_codes_match_help(
    monkeypatch: pytest.MonkeyPatch, code: str, status: int, expected_exit: int
) -> None:
    import argparse
    import asyncio

    from persiancraft import cli as cli_mod
    from persiancraft.pipeline.runner import PipelineExecutionError

    def _raise(coro: Any) -> Any:
        coro.close()
        raise PipelineExecutionError("blocked", status_code=status, code=code)

    monkeypatch.setattr(asyncio, "run", _raise)
    args = argparse.Namespace(
        project="p", dry_run=False, execute=True, expected_max_credits=0, preview_frames=None,
        contact_sheet=False, aspect=None, job_id=None,
    )  # fmt: skip
    assert cli_mod._cmd_render(object(), args) == expected_exit  # type: ignore[arg-type]
