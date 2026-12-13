#!/usr/bin/env python3
"""Fail-closed Claude Code PreToolUse hook enforcing PR #32 release-please file lock.

Blocks (exit code 2) any file edit or mutating Bash command targeting the 5 repo-root
release-please files while PR #32 is open:
  - pyproject.toml
  - uv.lock
  - .release-please-manifest.json
  - CHANGELOG.md
  - persiancraft/__init__.py

Any malformed input or unexpected error fails CLOSED (exit code 2).
"""

from __future__ import annotations

import json
import os
import posixpath
import re
import sys
from pathlib import Path
from typing import Any

LOCKED_ROOT_PATHS: frozenset[str] = frozenset(
    {
        "pyproject.toml",
        "uv.lock",
        ".release-please-manifest.json",
        "CHANGELOG.md",
        "persiancraft/__init__.py",
    }
)
LOCKED_ROOT_PATHS_FOLDED: frozenset[str] = frozenset(p.casefold() for p in LOCKED_ROOT_PATHS)
LOCKED_BASENAMES_FOLDED: frozenset[str] = frozenset(
    posixpath.basename(p).casefold() for p in LOCKED_ROOT_PATHS
)

_READONLY_CMD_PREFIX_RE = re.compile(
    r"^\s*(?:git\s+(?:diff|status|log|show|blame)\b|cat\b|head\b|tail\b|"
    r"grep\b|rg\b|cmp\b|diff\b|ls\b|stat\b|wc\b|sha256sum\b|uv\s+lock\s+--check\b)"
)
_MUTATING_BASH_RE = re.compile(
    r"(?:"
    r">>?\s*|"
    r"\btee\b|\bsed\s+-i|\bperl\s+-i|\bawk\s+-i|"
    r"\b(?:cp|mv|rm|touch|truncate|install|patch|chmod|ln)\b|"
    r"\bgit\s+(?:checkout|restore|reset|apply|rm|mv)\b|"
    r"\buv\s+(?:lock(?!\s+--check\b)|add|remove|sync\s+--upgrade)\b|"
    r"\bpython(?:3)?\b.*(?:\bwrite_text\b|\bwrite_bytes\b|\bopen\s*\(|\bos\.replace\b|\bshutil\.)"
    r")",
    re.IGNORECASE,
)


def _repo_root(payload: dict[str, Any]) -> Path:
    env_dir = os.environ.get("CLAUDE_PROJECT_DIR", "").strip()
    if env_dir:
        return Path(os.path.realpath(env_dir))
    raw_cwd = payload.get("cwd")
    if isinstance(raw_cwd, str) and raw_cwd.strip():
        cur = Path(os.path.realpath(raw_cwd))
        for candidate in (cur, *cur.parents):
            if (candidate / ".git").exists():
                return candidate
        return cur
    return Path(os.path.realpath(os.getcwd()))


def _canonical_repo_rel(raw_path: str, *, cwd: Path, root: Path) -> str | None:
    cleaned = raw_path.strip().replace("\\", "/")
    if not cleaned:
        return None
    p = Path(cleaned)
    if not p.is_absolute():
        p = cwd / p
    # Resolve symlinks even if leaf file does not exist yet
    try:
        resolved = Path(os.path.realpath(str(p)))
    except OSError:
        return None
    try:
        rel = resolved.relative_to(root)
    except ValueError:
        return None
    return posixpath.normpath(rel.as_posix())


def _extract_candidate_paths(tool_input: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    for key in ("file_path", "notebook_path", "path", "target_file"):
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            paths.append(val)
        elif val is not None and not isinstance(val, str):
            raise ValueError(f"Non-string path value in {key!r}")
    edits = tool_input.get("edits")
    if isinstance(edits, list):
        for item in edits:
            if isinstance(item, dict):
                fp = item.get("file_path") or item.get("path")
                if isinstance(fp, str) and fp.strip():
                    paths.append(fp)
    files = tool_input.get("files")
    if isinstance(files, list):
        for item in files:
            if isinstance(item, str) and item.strip():
                paths.append(item)
            elif isinstance(item, dict):
                fp = item.get("file_path") or item.get("path")
                if isinstance(fp, str) and fp.strip():
                    paths.append(fp)
    return paths


def _bash_targets_locked_file(command: str) -> str | None:
    cmd = command.strip()
    if not cmd:
        return None
    # Allow strictly single read-only commands with no shell chaining/redirection
    if _READONLY_CMD_PREFIX_RE.match(cmd) and not re.search(r"[;&|`$()<>]", cmd):
        return None
    if re.search(r"\buv\s+lock\b(?!\s+--check\b)", cmd):
        return "uv.lock (uv lock mutation)"
    if re.search(r"\buv\s+(?:add|remove)\b", cmd):
        return "pyproject.toml / uv.lock (uv dependency mutation)"
    if not _MUTATING_BASH_RE.search(cmd):
        return None
    folded = cmd.replace("\\", "/").casefold()
    for locked in sorted(LOCKED_ROOT_PATHS):
        target = locked.casefold()
        base = posixpath.basename(target)
        # Match full relative path or bare root filename token
        if re.search(rf"(?:^|[\s/'\"=]){re.escape(target)}(?:$|[\s'\"/:;,)])", folded):
            return locked
        if (
            base != "__init__.py"
            and re.search(rf"(?:^|[\s/'\"=]){re.escape(base)}(?:$|[\s'\"/:;,)])", folded)
            and not re.search(rf"(?:tests|fixtures|tmp)/[^\s'\"]*{re.escape(base)}", folded)
        ):
            return locked
    return None


def evaluate_hook_payload(raw_stdin: str) -> tuple[int, str]:
    """Return (exit_code, diagnostic_message). Exit code 2 blocks tool execution."""
    try:
        payload = json.loads(raw_stdin)
    except Exception as exc:
        return 2, f"Blocked (fail-closed): malformed PreToolUse JSON payload ({exc})"
    if not isinstance(payload, dict):
        return 2, "Blocked (fail-closed): PreToolUse payload must be a JSON object"
    tool_input = payload.get("tool_input")
    if not isinstance(tool_input, dict):
        return 2, "Blocked (fail-closed): PreToolUse tool_input must be a JSON object"

    tool_name = str(payload.get("tool_name") or "").strip()
    root = _repo_root(payload)
    raw_cwd = payload.get("cwd")
    cwd = Path(os.path.realpath(raw_cwd)) if isinstance(raw_cwd, str) and raw_cwd.strip() else root

    if tool_name == "Bash" or ("command" in tool_input and "file_path" not in tool_input):
        command = tool_input.get("command")
        if command is None or not isinstance(command, str):
            return 2, "Blocked (fail-closed): Bash tool_input.command must be a string"
        hit = _bash_targets_locked_file(command)
        if hit is not None:
            return 2, f"Blocked: PR #32 locked file mutation via Bash: {hit}"
        return 0, ""

    try:
        candidates = _extract_candidate_paths(tool_input)
    except ValueError as exc:
        return 2, f"Blocked (fail-closed): {exc}"

    if not candidates and any(
        k in tool_input for k in ("file_path", "notebook_path", "path", "target_file")
    ):
        return 2, "Blocked (fail-closed): empty or null file path in PreToolUse payload"

    for raw_path in candidates:
        rel = _canonical_repo_rel(raw_path, cwd=cwd, root=root)
        if rel is not None and rel.casefold() in LOCKED_ROOT_PATHS_FOLDED:
            return 2, f"Blocked: PR #32 locked file: {rel}"

    return 0, ""


def main() -> int:
    try:
        code, msg = evaluate_hook_payload(sys.stdin.read())
    except Exception as exc:  # pragma: no cover - fail-closed outer boundary
        print(f"Blocked (fail-closed): unexpected hook error ({exc})", file=sys.stderr)
        return 2
    if msg:
        print(msg, file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
