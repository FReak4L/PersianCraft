"""Adversarial unit tests for the fail-closed PR #32 PreToolUse lock guard hook."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HOOK_SCRIPT = REPO_ROOT / ".claude" / "hooks" / "pr32_lock_guard.py"
SETTINGS_JSON = REPO_ROOT / ".claude" / "settings.json"
SKILL_MD = REPO_ROOT / ".claude" / "skills" / "persiancraft-architect" / "SKILL.md"


def _run_hook(raw_input: str, *, project_dir: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["CLAUDE_PROJECT_DIR"] = str(project_dir)
    return subprocess.run(  # noqa: S603 - fixed local python hook invocation
        [sys.executable, str(HOOK_SCRIPT)],
        input=raw_input,
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=10,
    )


def test_claude_skill_package_layout_and_settings_valid() -> None:
    """Verify V6 Architect Skill directory layout, compact SKILL.md, and hook wiring."""
    assert HOOK_SCRIPT.is_file()
    settings = json.loads(SETTINGS_JSON.read_text(encoding="utf-8"))
    hook_entries = settings["hooks"]["PreToolUse"]
    assert hook_entries and "Bash" in hook_entries[0]["matcher"]
    assert "NotebookEdit" in hook_entries[0]["matcher"]
    assert hook_entries[0]["hooks"][0]["onFailure"] == "block"

    skill_lines = SKILL_MD.read_text(encoding="utf-8").splitlines()
    assert len(skill_lines) <= 150
    refs_dir = SKILL_MD.parent / "references"
    for ref in (
        "invariants.md",
        "provider-contracts.md",
        "blender-and-captions.md",
        "coderabbit-regression-matrix.md",
    ):
        assert (refs_dir / ref).is_file(), f"Missing reference {ref}"


@pytest.mark.parametrize(
    ("label", "payload"),
    [
        ("direct_pyproject", {"tool_name": "Edit", "tool_input": {"file_path": "pyproject.toml"}}),
        ("direct_uv_lock", {"tool_name": "Write", "tool_input": {"file_path": "uv.lock"}}),
        (
            "direct_manifest",
            {"tool_name": "Edit", "tool_input": {"file_path": ".release-please-manifest.json"}},
        ),
        ("direct_changelog", {"tool_name": "Edit", "tool_input": {"file_path": "CHANGELOG.md"}}),
        (
            "direct_init",
            {"tool_name": "Edit", "tool_input": {"file_path": "persiancraft/__init__.py"}},
        ),
        (
            "case_variant",
            {"tool_name": "Edit", "tool_input": {"file_path": "PYPROJECT.TOML"}},
        ),
        (
            "notebook_edit_path",
            {"tool_name": "NotebookEdit", "tool_input": {"notebook_path": "pyproject.toml"}},
        ),
        (
            "multiedit_nested_edits",
            {
                "tool_name": "MultiEdit",
                "tool_input": {"edits": [{"file_path": "persiancraft/__init__.py"}]},
            },
        ),
        (
            "bash_sed_mutate",
            {"tool_name": "Bash", "tool_input": {"command": "sed -i 's/2.0/2.1/' pyproject.toml"}},
        ),
        (
            "bash_uv_lock_mutate",
            {"tool_name": "Bash", "tool_input": {"command": "uv lock"}},
        ),
        (
            "bash_redirect_changelog",
            {"tool_name": "Bash", "tool_input": {"command": "echo hi >> CHANGELOG.md"}},
        ),
        (
            "null_file_path_fail_closed",
            {"tool_name": "Edit", "tool_input": {"file_path": None}},
        ),
        (
            "null_tool_input_fail_closed",
            {"tool_name": "Edit", "tool_input": None},
        ),
    ],
)
def test_pr32_hook_blocks_adversarial_payloads(
    tmp_path: Path, label: str, payload: dict[str, object]
) -> None:
    """Every locked-file mutation and malformed payload MUST fail closed with exit code 2."""
    res = _run_hook(json.dumps(payload), project_dir=tmp_path)
    assert res.returncode == 2, f"{label} expected rc=2, got rc={res.returncode}: {res.stderr}"
    assert "Blocked" in res.stderr


def test_pr32_hook_blocks_relative_subdir_symlinks_and_allows_safe_paths(tmp_path: Path) -> None:
    """Verify relative cwd, symlink canonicalization, invalid JSON, and non-root allowlist."""
    pkg = tmp_path / "persiancraft"
    pkg.mkdir()
    (pkg / "__init__.py").write_text('__version__ = "2.0.0"\n', encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    link = tmp_path / "sneaky_link.toml"
    link.symlink_to(tmp_path / "pyproject.toml")

    # Relative path from subdirectory persiancraft/ -> persiancraft/__init__.py MUST block
    rel_res = _run_hook(
        json.dumps(
            {
                "tool_name": "Edit",
                "cwd": str(pkg),
                "tool_input": {"file_path": "__init__.py"},
            }
        ),
        project_dir=tmp_path,
    )
    assert rel_res.returncode == 2

    # Symlink pointing to locked pyproject.toml MUST block
    sym_res = _run_hook(
        json.dumps({"tool_name": "Edit", "tool_input": {"file_path": str(link)}}),
        project_dir=tmp_path,
    )
    assert sym_res.returncode == 2

    # Malformed JSON MUST fail closed (rc=2)
    bad_json = _run_hook("{not valid json", project_dir=tmp_path)
    assert bad_json.returncode == 2

    # Non-root fixture file MUST be allowed (no false positive)
    fixture_toml = tmp_path / "tests" / "fixtures" / "pyproject.toml"
    fixture_res = _run_hook(
        json.dumps({"tool_name": "Edit", "tool_input": {"file_path": str(fixture_toml)}}),
        project_dir=tmp_path,
    )
    assert fixture_res.returncode == 0, fixture_res.stderr

    # Read-only Bash checks (`uv lock --check`, `git diff`) MUST be allowed
    for safe_cmd in (
        "uv lock --check",
        "git diff --name-only -- pyproject.toml uv.lock",
        "cat pyproject.toml",
        "pytest -q tests/test_pr32_lock_guard_hook.py",
        "uvx ruff==0.17.7 check .",
        "uvx ty==1.4.0 check persiancraft",
        "node --check renderer/engine/cdp_pipe.mjs",
        "rm tests/fixtures/pyproject.toml",
    ):
        ok_res = _run_hook(
            json.dumps({"tool_name": "Bash", "tool_input": {"command": safe_cmd}}),
            project_dir=tmp_path,
        )
        assert ok_res.returncode == 0, f"{safe_cmd} unexpectedly blocked: {ok_res.stderr}"


def test_pr32_hook_blocks_directory_mutations_git_output_unclassified_and_cwd_relative(
    tmp_path: Path,
) -> None:
    """PR #38 CodeRabbit regressions (#1-#4): dir mutations, git --output, unclassified, cwd."""
    pkg = tmp_path / "persiancraft"
    pkg.mkdir()
    (pkg / "__init__.py").write_text('__version__ = "2.0.0"\n', encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()

    # 1. Directory mutations affecting protected descendants MUST block
    for dir_cmd in (
        "rm -rf persiancraft",
        "mv persiancraft persiancraft_bak",
        "git rm -r persiancraft",
        "rm -rf .",
    ):
        res = _run_hook(
            json.dumps({"tool_name": "Bash", "tool_input": {"command": dir_cmd}}),
            project_dir=tmp_path,
        )
        assert res.returncode == 2, f"{dir_cmd} should be blocked, got rc={res.returncode}"

    # 2. Git output-producing options MUST NOT bypass via read-only early return
    for git_out_cmd in (
        "git diff --no-index --output=pyproject.toml before after",
        "git diff --output pyproject.toml",
        "git log --output=CHANGELOG.md -n 1",
    ):
        res = _run_hook(
            json.dumps({"tool_name": "Bash", "tool_input": {"command": git_out_cmd}}),
            project_dir=tmp_path,
        )
        assert res.returncode == 2, f"{git_out_cmd} should be blocked, got rc={res.returncode}"

    # 3. Unclassified Bash commands MUST fail closed
    for uncl_cmd in (
        "python3 -c 'from pathlib import Path; Path(\"pyproject.toml\").unlink()'",
        "bash -c 'rm pyproject.toml'",
        "perl -e 'unlink \"uv.lock\"'",
        "sed -n 'w pyproject.toml' README.md",
    ):
        res = _run_hook(
            json.dumps({"tool_name": "Bash", "tool_input": {"command": uncl_cmd}}),
            project_dir=tmp_path,
        )
        assert res.returncode == 2, f"{uncl_cmd} should be blocked, got rc={res.returncode}"

    # 4. Bash cwd-relative targets resolve against cwd and root
    for rel_cmd in ("printf x >> __init__.py", "rm __init__.py", "touch __init__.py"):
        blocked = _run_hook(
            json.dumps(
                {"tool_name": "Bash", "cwd": str(pkg), "tool_input": {"command": rel_cmd}}
            ),
            project_dir=tmp_path,
        )
        assert blocked.returncode == 2, f"cwd=persiancraft {rel_cmd} should be blocked"

    # Same relative target inside non-protected tests/ subdir is allowed
    ok_tests = _run_hook(
        json.dumps(
            {
                "tool_name": "Bash",
                "cwd": str(tests_dir),
                "tool_input": {"command": "printf x >> __init__.py"},
            }
        ),
        project_dir=tmp_path,
    )
    assert ok_tests.returncode == 0, ok_tests.stderr
