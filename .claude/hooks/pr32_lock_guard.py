#!/usr/bin/env python3
"""Fail-closed Claude Code PreToolUse hook enforcing PR #32 release-please file lock.

Blocks (exit code 2) any file edit or Bash command that targets (or cannot be proven
safe against) the 5 repo-root release-please files while PR #32 is open:
  - pyproject.toml
  - uv.lock
  - .release-please-manifest.json
  - CHANGELOG.md
  - persiancraft/__init__.py

Scope & enforcement model:
  - This hook is a pre-invocation command/path defense-in-depth guard. It does NOT
    OS-sandbox arbitrary Python code executed inside allowed QA runners (`pytest`,
    `evals.harness`). Pair it with the mandatory post-run `git diff --name-only` lock
    check and CI enforcement.
  - `.claude/settings.json` configures `"onFailure": "block"`, which requires
    Claude Code >= v2.1.295; older clients fall back to the post-run `git diff` gate
    if hook startup fails.

Any malformed input, unverified command, or unexpected error fails CLOSED (exit code 2).
"""

from __future__ import annotations

import json
import os
import posixpath
import re
import shlex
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

_TRUSTED_SYSTEM_BIN_DIRS: frozenset[str] = frozenset({"/usr/bin", "/bin", "/usr/local/bin"})
_TRUSTED_VENV_TOOLS: frozenset[str] = frozenset({"pytest", "python", "python3"})
_UVX_TOOL_SPEC_RE = re.compile(r"^((?:ruff|ty|zizmor))(?:==[0-9A-Za-z._+-]+)?$", re.IGNORECASE)
_GIT_DIFF_DRIVER_CONFIG_RE = re.compile(r"^\s*(?:textconv|external|command)\s*=", re.IGNORECASE)
_GIT_INCLUDE_PATH_RE = re.compile(r"^\s*path\s*=\s*(.+)$", re.IGNORECASE)
_GIT_ATTR_DIFF_RE = re.compile(r"(?:^|\s)diff=", re.IGNORECASE)
_ATTR_WALK_SKIP_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "node_modules", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
)

_STRICT_READONLY_PROGS: frozenset[str] = frozenset(
    {
        "cat",
        "head",
        "tail",
        "grep",
        "rg",
        "cmp",
        "diff",
        "ls",
        "stat",
        "wc",
        "sha256sum",
        "pwd",
        "echo",
        "printf",
        "true",
        "false",
    }
)
_GIT_READONLY_SUBCMDS: frozenset[str] = frozenset(
    {"diff", "status", "log", "show", "blame", "rev-parse", "ls-files"}
)
_GIT_DIR_MUTATING_SUBCMDS: frozenset[str] = frozenset({"rm", "mv"})
_GIT_PATH_MUTATING_SUBCMDS: frozenset[str] = frozenset({"checkout", "restore", "add"})
_GIT_FORBIDDEN_READONLY_FLAGS: frozenset[str] = frozenset(
    {"--output", "-o", "--ext-diff", "--exec"}
)
_SHELL_FORBIDDEN_UNQUOTED_CHARS: frozenset[str] = frozenset({";", "&", "|", "`", "(", ")", "<"})
_GLOB_CHARS: frozenset[str] = frozenset({"*", "?", "["})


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


def _is_locked_or_ancestor(rel: str, *, include_ancestors: bool) -> str | None:
    folded = posixpath.normpath(rel).casefold()
    if folded in LOCKED_ROOT_PATHS_FOLDED:
        for locked in sorted(LOCKED_ROOT_PATHS):
            if locked.casefold() == folded:
                return locked
        return rel
    if include_ancestors:
        if folded == ".":
            return ". (repository root contains locked PR #32 files)"
        for locked in sorted(LOCKED_ROOT_PATHS):
            if locked.casefold().startswith(f"{folded}/"):
                return f"{rel} (contains locked {locked})"
    return None


def _operand_conflicts_with_locked(
    operand: str,
    *,
    cwd: Path,
    root: Path,
    include_ancestors: bool,
) -> str | None:
    cleaned = operand.strip()
    if not cleaned:
        return None
    if (
        "$" in cleaned
        or "`" in cleaned
        or "{" in cleaned
        or "}" in cleaned
        or cleaned.startswith("~")
    ):
        return f"unresolved shell expansion operand '{operand}'"
    if any(ch in cleaned for ch in _GLOB_CHARS):
        return f"wildcard operand '{operand}' cannot be safely resolved against PR #32 lock"
    rel = _canonical_repo_rel(cleaned, cwd=cwd, root=root)
    if rel is None:
        return None
    return _is_locked_or_ancestor(rel, include_ancestors=include_ancestors)


def _check_git_pathspec_operand(operand: str, *, cwd: Path, root: Path) -> str | None:
    cleaned = operand.strip()
    if cleaned.startswith(":"):
        return f"git pathspec magic '{operand}' cannot be safely verified against PR #32 lock"
    return _operand_conflicts_with_locked(operand, cwd=cwd, root=root, include_ancestors=True)


def _resolve_trusted_program(prog: str) -> str | None:
    """Resolve executable to canonical name ONLY if bare PATH cmd, system bin, or .venv QA bin."""
    cleaned = prog.strip()
    if not cleaned or "\\" in cleaned:
        return None
    if "/" not in cleaned:
        return cleaned.lower()
    raw_parts = [p for p in cleaned.split("/") if p]
    if ".." in raw_parts:
        return None
    norm = posixpath.normpath(cleaned)
    base = posixpath.basename(norm).lower()
    parent = posixpath.dirname(norm)
    if parent in _TRUSTED_SYSTEM_BIN_DIRS:
        return base
    norm_parts = [p for p in norm.split("/") if p]
    if (
        len(norm_parts) >= 3
        and norm_parts[-3] == ".venv"
        and norm_parts[-2] == "bin"
        and base in _TRUSTED_VENV_TOOLS
    ):
        return base
    return None


def _config_has_diff_driver_exec(
    config_path: Path,
    *,
    _visited: set[Path] | None = None,
    _depth: int = 0,
) -> bool:
    if _depth > 8:
        return True  # fail closed on deeply nested git config includes
    if not config_path.is_file():
        return False
    try:
        canonical = config_path.resolve()
    except OSError:
        return True
    visited = _visited if _visited is not None else set()
    if canonical in visited:
        return False
    visited.add(canonical)
    try:
        text = canonical.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return True  # fail closed if repo git config is unreadable
    in_diff_section = False
    in_include_section = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", ";")):
            continue
        if line.startswith("[") and line.endswith("]"):
            header = line[1:-1].strip().lower()
            in_diff_section = header == "diff" or header.startswith("diff ")
            in_include_section = (
                header == "include"
                or header.startswith("include ")
                or header.startswith("includeif ")
            )
            continue
        if in_diff_section and _GIT_DIFF_DRIVER_CONFIG_RE.match(line):
            return True
        if in_include_section:
            inc_match = _GIT_INCLUDE_PATH_RE.match(line)
            if inc_match is not None:
                raw_inc = inc_match.group(1).strip().strip('"').strip("'")
                if raw_inc:
                    inc_path = Path(raw_inc).expanduser()
                    if not inc_path.is_absolute():
                        inc_path = canonical.parent / inc_path
                    if _config_has_diff_driver_exec(
                        inc_path, _visited=visited, _depth=_depth + 1
                    ):
                        return True
    return False


def _attributes_has_diff_driver(attr_path: Path) -> bool:
    if not attr_path.is_file():
        return False
    try:
        text = attr_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return True  # fail closed if attributes unreadable
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if _GIT_ATTR_DIFF_RE.search(line):
            return True
    return False


def _repo_tree_has_gitattributes_diff_driver(root: Path) -> bool:
    """Scan root and nested subdirectories for any `.gitattributes` selecting a diff driver."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _ATTR_WALK_SKIP_DIRS]
        if ".gitattributes" in filenames and _attributes_has_diff_driver(
            Path(dirpath) / ".gitattributes"
        ):
            return True
    return False


def _git_repo_has_external_diff_or_textconv(root: Path) -> bool:
    """Return True if env, any .gitattributes, or effective git config enables diff helpers."""
    if os.environ.get("GIT_EXTERNAL_DIFF"):
        return True
    env_cfg = os.environ.get("GIT_CONFIG_PARAMETERS", "")
    if any(k in env_cfg.lower() for k in ("textconv", "diff.", "external")):
        return True
    if _repo_tree_has_gitattributes_diff_driver(root):
        return True
    git_dirs: list[Path] = []
    dot_git = root / ".git"
    if dot_git.is_dir():
        git_dirs.append(dot_git)
    elif dot_git.is_file():
        try:
            content = dot_git.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            return True
        if content.lower().startswith("gitdir:"):
            raw_gd = content.split(":", 1)[1].strip()
            gd = Path(raw_gd)
            if not gd.is_absolute():
                gd = (root / gd).resolve()
            git_dirs.append(gd)
            common_file = gd / "commondir"
            if common_file.is_file():
                try:
                    raw_common = common_file.read_text(encoding="utf-8", errors="ignore").strip()
                    if raw_common:
                        common_path = Path(raw_common)
                        if not common_path.is_absolute():
                            common_path = (gd / common_path).resolve()
                        if common_path not in git_dirs:
                            git_dirs.append(common_path)
                except OSError:
                    return True
    for gd in git_dirs:
        if _config_has_diff_driver_exec(gd / "config"):
            return True
        if _attributes_has_diff_driver(gd / "info" / "attributes"):
            return True
    # Also inspect user/global git config if explicitly overridden via GIT_CONFIG_GLOBAL
    global_cfg = os.environ.get("GIT_CONFIG_GLOBAL", "").strip()
    return bool(global_cfg and _config_has_diff_driver_exec(Path(global_cfg).expanduser()))


def _git_diff_helpers_safe(subcmd: str, subargs: list[str]) -> bool:
    """Return True iff git diff/show/log options provably disable ext-diff & textconv."""
    opts = subargs[: subargs.index("--")] if "--" in subargs else subargs
    ext_diff_disabled = False
    textconv_disabled = False
    has_summary_only = False
    has_patch_output = False
    summary_flags = {"--name-only", "--name-status", "--stat", "--numstat", "--shortstat"}
    patch_flags = {
        "-p",
        "-u",
        "--patch",
        "--patch-with-raw",
        "--patch-with-stat",
        "--raw",
        "-c",
        "--cc",
        "-m",
        "--word-diff",
        "--color-words",
    }
    for tok in opts:
        low = tok.lower()
        if low == "--no-ext-diff":
            ext_diff_disabled = True
        elif low == "--ext-diff":
            ext_diff_disabled = False
        elif low == "--no-textconv":
            textconv_disabled = True
        elif low == "--textconv":
            textconv_disabled = False
        elif low in summary_flags or low.startswith("--stat="):
            has_summary_only = True
        elif (
            low in patch_flags
            or low.startswith(("--patch-", "--word-diff=", "--color-words=", "-u", "--unified"))
            or (
                tok.startswith("-")
                and not tok.startswith("--")
                and len(tok) > 1
                and any(ch in tok[1:] for ch in ("p", "u", "U"))
            )
        ):
            has_patch_output = True
    if ext_diff_disabled and textconv_disabled:
        return True
    if has_summary_only and not has_patch_output:
        return subcmd != "show" or any(t in {"-s", "--no-patch"} for t in opts)
    return False


def _is_safe_pytest_args(args: list[str]) -> bool:
    """Reject pytest options that write arbitrary output files, override ini, or load plugins."""
    forbidden_exact = {
        "-o",
        "--override-ini",
        "--junitxml",
        "--junit-xml",
        "--result-log",
        "--log-file",
        "--basetemp",
        "--debug",
        "-p",
        "-c",
        "--rootdir",
        "--confcutdir",
        "--cov-config",
    }
    forbidden_prefixes = (
        "--override-ini=",
        "--junitxml=",
        "--junit-xml=",
        "--result-log=",
        "--log-file=",
        "--basetemp=",
        "--debug=",
        "--rootdir=",
        "--confcutdir=",
        "--cov-config=",
    )
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--":
            break
        if tok in forbidden_exact or any(tok.startswith(pref) for pref in forbidden_prefixes):
            return False
        if tok.startswith(("-o", "-p", "-c")) and len(tok) > 2 and not tok.startswith("--"):
            return False
        if tok == "--cov-report":
            if i + 1 >= len(args) or not args[i + 1].startswith("term"):
                return False
            i += 2
            continue
        if tok.startswith("--cov-report="):
            report_val = tok.split("=", 1)[1]
            if not report_val.startswith("term"):
                return False
        i += 1
    return True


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


def _split_redirections(cmd: str) -> tuple[str, list[str]] | tuple[None, list[str]]:
    """Reject chaining/subshells/command-substitution and split simple `>` / `>>` targets."""
    if "\n" in cmd or "\r" in cmd or "\x00" in cmd:
        return None, ["multiline or control-character Bash command cannot be verified"]

    out_chars: list[str] = []
    redirect_targets: list[str] = []
    in_single = False
    in_double = False
    i = 0
    n = len(cmd)

    while i < n:
        ch = cmd[i]
        if in_single:
            out_chars.append(ch)
            if ch == "'":
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == "\\" and i + 1 < n:
                out_chars.append(ch)
                out_chars.append(cmd[i + 1])
                i += 2
                continue
            if ch == "`" or (ch == "$" and i + 1 < n and cmd[i + 1] == "("):
                return None, ["command substitution in Bash cannot be statically verified"]
            out_chars.append(ch)
            if ch == '"':
                in_double = False
            i += 1
            continue

        if ch == "\\" and i + 1 < n:
            out_chars.append(ch)
            out_chars.append(cmd[i + 1])
            i += 2
            continue
        if ch == "'":
            in_single = True
            out_chars.append(ch)
            i += 1
            continue
        if ch == '"':
            in_double = True
            out_chars.append(ch)
            i += 1
            continue
        if ch == "$" and i + 1 < n and cmd[i + 1] == "(":
            return None, ["command substitution in Bash cannot be statically verified"]
        if ch in _SHELL_FORBIDDEN_UNQUOTED_CHARS:
            return None, [f"shell operator '{ch}' cannot be statically verified"]
        if ch == ">":
            # Strip optional single-digit fd prefix immediately preceding '>'
            if out_chars and out_chars[-1].isdigit() and (
                len(out_chars) == 1 or out_chars[-2].isspace()
            ):
                out_chars.pop()
            i += 1
            if i < n and cmd[i] in {">", "|"}:
                i += 1
            if i < n and cmd[i] == "&":
                return None, ["fd redirection '>&' cannot be statically verified"]
            while i < n and cmd[i].isspace():
                i += 1
            if i >= n:
                return None, ["missing output redirection target"]
            target_buf: list[str] = []
            t_single = False
            t_double = False
            while i < n:
                tc = cmd[i]
                if t_single:
                    if tc == "'":
                        t_single = False
                    else:
                        target_buf.append(tc)
                    i += 1
                    continue
                if t_double:
                    if tc == "\\" and i + 1 < n:
                        target_buf.append(cmd[i + 1])
                        i += 2
                        continue
                    if tc == "`" or (tc == "$" and i + 1 < n and cmd[i + 1] == "("):
                        return None, ["command substitution in redirection target"]
                    if tc == '"':
                        t_double = False
                    else:
                        target_buf.append(tc)
                    i += 1
                    continue
                if tc.isspace() or tc in _SHELL_FORBIDDEN_UNQUOTED_CHARS or tc == ">":
                    break
                if tc == "\\" and i + 1 < n:
                    target_buf.append(cmd[i + 1])
                    i += 2
                    continue
                if tc == "'":
                    t_single = True
                    i += 1
                    continue
                if tc == '"':
                    t_double = True
                    i += 1
                    continue
                target_buf.append(tc)
                i += 1
            if t_single or t_double or not target_buf:
                return None, ["unparseable output redirection target"]
            redirect_targets.append("".join(target_buf))
            out_chars.append(" ")
            continue
        out_chars.append(ch)
        i += 1

    if in_single or in_double:
        return None, ["unterminated quote in Bash command"]
    return "".join(out_chars).strip(), redirect_targets


def _has_forbidden_git_readonly_option(args: list[str]) -> bool:
    for arg in args:
        if arg == "--":
            break
        low = arg.lower()
        if (
            low in _GIT_FORBIDDEN_READONLY_FLAGS
            or low.startswith("--output=")
            or low.startswith("--exec=")
            or (low.startswith("-o") and len(low) > 2)
        ):
            return True
    return False


def _extract_positional_operands(
    args: list[str],
    *,
    flags_with_value: frozenset[str] = frozenset(),
) -> list[str]:
    operands: list[str] = []
    after_dd = False
    i = 0
    while i < len(args):
        tok = args[i]
        if after_dd:
            operands.append(tok)
            i += 1
            continue
        if tok == "--":
            after_dd = True
            i += 1
            continue
        if tok in flags_with_value:
            i += 2
            continue
        if tok.startswith("-") and tok != "-":
            i += 1
            continue
        operands.append(tok)
        i += 1
    return operands


def _check_copy_or_move_targets(
    operands: list[str],
    *,
    cwd: Path,
    root: Path,
    dest_dir_override: str | None,
    sources_mutated: bool,
    dest_include_ancestors: bool | None = None,
) -> str | None:
    if dest_dir_override is not None:
        sources = operands
        dest = dest_dir_override
        if not sources:
            return "missing source operands"
    else:
        if len(operands) < 2:
            return "insufficient operands for file transfer command"
        sources = operands[:-1]
        dest = operands[-1]

    if sources_mutated:
        for src in sources:
            hit = _operand_conflicts_with_locked(src, cwd=cwd, root=root, include_ancestors=True)
            if hit is not None:
                return hit

    # Direct destination check (for mv/cp overwriting a locked file or moving/linking ancestor dir)
    dest_ancestors = sources_mutated if dest_include_ancestors is None else dest_include_ancestors
    dest_hit = _operand_conflicts_with_locked(
        dest, cwd=cwd, root=root, include_ancestors=dest_ancestors
    )
    if dest_hit is not None:
        return dest_hit

    # If destination is a directory (or multiple sources -> must be dir), check dest/basename(src)
    dest_is_dir = dest.endswith(("/", "\\")) or len(sources) > 1
    if not dest_is_dir and not any(ch in dest for ch in _GLOB_CHARS) and "$" not in dest:
        p_dest = Path(dest)
        if not p_dest.is_absolute():
            p_dest = cwd / p_dest
        dest_is_dir = p_dest.is_dir()
    if dest_is_dir:
        for src in sources:
            if (
                any(ch in src for ch in _GLOB_CHARS)
                or "$" in src
                or "`" in src
                or "{" in src
                or "}" in src
            ):
                return f"cannot verify dynamic source '{src}' into directory '{dest}'"
            src_base = posixpath.basename(src.replace("\\", "/").rstrip("/"))
            if not src_base:
                return f"cannot verify source '{src}' into directory '{dest}'"
            combined = f"{dest.rstrip('/')}/{src_base}"
            hit = _operand_conflicts_with_locked(
                combined, cwd=cwd, root=root, include_ancestors=True
            )
            if hit is not None:
                return hit
    return None


def _has_forbidden_copy_mode_flags(args: list[str]) -> bool:
    """Return True if cp/install/ln args use recursive, archive, parents, or -T modes."""
    forbidden_long = {"--recursive", "--archive", "--no-target-directory", "--parents"}
    for tok in args:
        if tok == "--":
            break
        if tok in forbidden_long:
            return True
        if (
            tok.startswith("-")
            and not tok.startswith("--")
            and len(tok) > 1
            and any(ch in tok[1:] for ch in ("r", "R", "a", "T"))
        ):
            return True
    return False


def _has_forbidden_backup_flags(args: list[str]) -> bool:
    """Return True if mv/cp/ln/install args request backup files (-b/--backup/-S/--suffix)."""
    for tok in args:
        if tok == "--":
            break
        if (
            tok in {"-b", "-S", "--backup", "--suffix"}
            or tok.startswith(("--backup=", "--suffix="))
            or (
                tok.startswith("-")
                and not tok.startswith("--")
                and len(tok) > 1
                and any(ch in tok[1:] for ch in ("b", "S"))
            )
        ):
            return True
    return False


def _is_safe_uvx_check(args: list[str]) -> bool:
    idx = 0
    while idx < len(args) and args[idx].startswith("-"):
        tok = args[idx]
        if tok in {"--python", "-p"}:
            if idx + 1 >= len(args) or args[idx + 1].startswith("-"):
                return False
            idx += 2
        elif tok.startswith("--python=") or tok in {"--offline", "--no-cache", "--quiet", "-q"}:
            idx += 1
        else:
            # Reject --from, --with, --index-url, --find-links, and any unknown uvx flags.
            return False
    if idx >= len(args):
        return False
    tool_spec = args[idx]
    rest = args[idx + 1 :]
    match = _UVX_TOOL_SPEC_RE.match(tool_spec)
    if match is None:
        return False
    tool_name = match.group(1).lower()
    if tool_name == "ruff":
        if "check" not in rest:
            return False
        return not any(
            a in {"--fix", "--unsafe-fixes", "--fix-only", "--add-noqa", "-o", "--output-file"}
            or a.startswith(("--output-file=", "--cache-dir="))
            or a == "--cache-dir"
            for a in rest
        )
    if tool_name == "ty":
        if "check" not in rest:
            return False
        return not any(
            a in {"-o", "--output-file"} or a.startswith("--output-file=") for a in rest
        )
    if tool_name == "zizmor":
        return not any(
            a in {"--fix", "-o", "--output-file"} or a.startswith(("--fix=", "--output-file="))
            for a in rest
        )
    return False


def _bash_targets_locked_file(command: str, *, cwd: Path, root: Path) -> str | None:
    cmd = command.strip()
    if not cmd:
        return None

    base_cmd, redirects_or_err = _split_redirections(cmd)
    if base_cmd is None:
        return redirects_or_err[0]
    redirect_targets = redirects_or_err

    for target in redirect_targets:
        hit = _operand_conflicts_with_locked(target, cwd=cwd, root=root, include_ancestors=True)
        if hit is not None:
            return hit

    if not base_cmd:
        return None

    try:
        tokens = shlex.split(base_cmd)
    except ValueError as exc:
        return f"unparseable Bash command ({exc})"
    if not tokens:
        return None

    prog = tokens[0]
    args = tokens[1:]
    prog_name = _resolve_trusted_program(prog)
    if prog_name is None:
        return f"untrusted executable path '{prog}' cannot be verified against PR #32 lock"
    has_redirection = bool(redirect_targets)

    # 1. Explicit uv dependency-lock rules
    if prog_name == "uv":
        if not has_redirection and len(args) >= 2 and args[0] == "lock" and "--check" in args[1:]:
            return None
        if args and args[0] == "lock":
            return "uv.lock (uv lock mutation)"
        if args and args[0] in {"add", "remove"}:
            return "pyproject.toml / uv.lock (uv dependency mutation)"
        return f"unclassified uv command '{' '.join(args[:2])}' cannot be verified"

    # 2. Strict read-only commands (also permitted with already-verified safe redirection targets)
    if prog_name in _STRICT_READONLY_PROGS:
        if any(a == "--output" or a.startswith("--output=") for a in args):
            return f"output-writing flag on '{prog_name}' cannot be verified"
        if prog_name == "rg" and any(a == "--pre" or a.startswith("--pre=") for a in args):
            return "rg --pre executes arbitrary commands and cannot be verified"
        return None

    # 3. Git commands: check options before read-only allow, resolve operands for mutating subcmds
    if prog_name == "git":
        if not args:
            return None
        if args[0].startswith("-"):
            return f"git global option '{args[0]}' cannot be verified as read-only"
        subcmd = args[0].lower()
        subargs = args[1:]
        if subcmd in _GIT_READONLY_SUBCMDS:
            if _has_forbidden_git_readonly_option(subargs):
                return f"git {subcmd} with output/external option is not read-only"
            if (
                subcmd in {"diff", "show", "log"}
                and _git_repo_has_external_diff_or_textconv(root)
                and not _git_diff_helpers_safe(subcmd, subargs)
            ):
                return (
                    f"git {subcmd} blocked: repo configures diff driver/textconv; "
                    "pass --no-ext-diff --no-textconv (without re-enabling) or summary-only flags"
                )
            return None
        if has_redirection:
            return f"mutating git {subcmd} with redirection cannot be verified"
        if subcmd in _GIT_DIR_MUTATING_SUBCMDS:
            operands = _extract_positional_operands(subargs)
            if not operands:
                return f"git {subcmd} missing target operands"
            for op in operands:
                if op.strip().startswith(":"):
                    return (
                        f"git pathspec magic '{op}' cannot be safely verified against PR #32 lock"
                    )
            if subcmd == "mv":
                return _check_copy_or_move_targets(
                    operands, cwd=cwd, root=root, dest_dir_override=None, sources_mutated=True
                )
            for op in operands:
                hit = _check_git_pathspec_operand(op, cwd=cwd, root=root)
                if hit is not None:
                    return hit
            return None
        if subcmd in _GIT_PATH_MUTATING_SUBCMDS:
            if subcmd == "checkout":
                if "--" not in subargs:
                    return (
                        "git checkout without explicit '-- <paths>' separator (branch switch) "
                        "is blocked while PR #32 lock is active"
                    )
                dd_idx = subargs.index("--")
                pre_dd = subargs[:dd_idx]
                forbidden_co = {
                    "-b",
                    "-B",
                    "--orphan",
                    "-t",
                    "--track",
                    "-p",
                    "--patch",
                    "-f",
                    "--force",
                    "-m",
                    "--merge",
                    "--detach",
                    "--theirs",
                    "--ours",
                    "--guess",
                    "--no-guess",
                    "--recurse-submodules",
                }
                if any(
                    a in forbidden_co or a.startswith(("--track=", "--conflict="))
                    for a in pre_dd
                ):
                    return "git checkout branch/force/interactive option is blocked under PR #32"
                path_ops = subargs[dd_idx + 1 :]
                if not path_ops:
                    return "git checkout missing explicit path operands after '--'"
                for op in path_ops:
                    hit = _check_git_pathspec_operand(op, cwd=cwd, root=root)
                    if hit is not None:
                        return hit
                return None
            if subcmd == "add" and any(
                a
                in {
                    "-A",
                    "--all",
                    "-u",
                    "--update",
                    "-p",
                    "--patch",
                    "-i",
                    "--interactive",
                    "-e",
                    "--edit",
                }
                for a in subargs
            ):
                return "git add --all/--update/interactive could stage locked files"
            if subcmd == "restore" and any(
                a in {"-p", "--patch", "-m", "--merge"} for a in subargs
            ):
                return "git restore interactive/merge option cannot be verified"
            if "--" in subargs:
                operands = subargs[subargs.index("--") + 1 :]
            else:
                operands = _extract_positional_operands(
                    subargs, flags_with_value=frozenset({"-s", "--source"})
                )
            if not operands:
                return f"git {subcmd} without explicit safe path operands cannot be verified"
            for op in operands:
                hit = _check_git_pathspec_operand(op, cwd=cwd, root=root)
                if hit is not None:
                    return hit
            return None
        return f"unclassified git subcommand '{subcmd}' cannot be verified"

    # 4. Known read-only verification / QA commands (no redirections)
    if not has_redirection:
        if prog_name == "pytest":
            if not _is_safe_pytest_args(args):
                return "pytest output-writing, ini-override, or plugin flag cannot be verified"
            return None
        if prog_name == "node" and "--check" in args and not any(
            a in {"-e", "--eval", "-p", "--print"} for a in args
        ):
            return None
        if prog_name == "ruff" and "check" in args and not any(
            a in {"--fix", "--unsafe-fixes", "--fix-only", "--add-noqa", "-o", "--output-file"}
            or a.startswith(("--output-file=", "--cache-dir="))
            or a == "--cache-dir"
            for a in args
        ):
            return None
        if prog_name == "ty" and "check" in args and not any(
            a in {"-o", "--output-file"} or a.startswith("--output-file=") for a in args
        ):
            return None
        if prog_name == "zizmor" and not any(
            a in {"--fix", "-o", "--output-file"} or a.startswith(("--fix=", "--output-file="))
            for a in args
        ):
            return None
        if prog_name == "uvx" and _is_safe_uvx_check(args):
            return None
        if prog_name in {"python", "python3"} and len(args) >= 2 and args[0] == "-m":
            if args[1] == "evals.harness":
                return None
            if args[1] == "pytest":
                if not _is_safe_pytest_args(args[2:]):
                    return (
                        "python -m pytest output-writing, ini-override, or plugin flag "
                        "cannot be verified"
                    )
                return None

    # 5. Known file-mutating commands whose target operands can be statically resolved
    if prog_name in {"rm", "rmdir"}:
        operands = _extract_positional_operands(args)
        if not operands:
            return f"{prog_name} missing target operands"
        for op in operands:
            hit = _operand_conflicts_with_locked(op, cwd=cwd, root=root, include_ancestors=True)
            if hit is not None:
                return hit
        return None

    if prog_name in {"mv", "cp", "ln", "install"}:
        if _has_forbidden_backup_flags(args):
            return (
                f"{prog_name} backup options (-b/--backup/-S/--suffix) cannot be statically "
                "verified against PR #32 lock"
            )
        if prog_name in {"cp", "install", "ln"} and _has_forbidden_copy_mode_flags(args):
            return (
                f"{prog_name} recursive/archive/no-target-directory mode cannot be statically "
                "verified against PR #32 lock"
            )
        dest_override: str | None = None
        for idx, tok in enumerate(args):
            if tok == "--":
                break
            if tok in {"-t", "--target-directory"} and idx + 1 < len(args):
                dest_override = args[idx + 1]
            elif tok.startswith("--target-directory="):
                dest_override = tok.split("=", 1)[1]
        operands = _extract_positional_operands(
            args,
            flags_with_value=frozenset(
                {"-t", "--target-directory", "-S", "--suffix", "-m", "-o", "-g"}
            ),
        )
        return _check_copy_or_move_targets(
            operands,
            cwd=cwd,
            root=root,
            dest_dir_override=dest_override,
            sources_mutated=(prog_name == "mv"),
            dest_include_ancestors=(prog_name in {"mv", "ln"}),
        )

    if prog_name in {"touch", "truncate", "mkdir", "chmod", "chown"}:
        flags_val: frozenset[str] = frozenset()
        if prog_name == "touch":
            flags_val = frozenset({"-d", "--date", "-r", "--reference", "-t"})
        elif prog_name == "truncate":
            flags_val = frozenset({"-s", "--size", "-r", "--reference"})
        elif prog_name == "mkdir":
            flags_val = frozenset({"-m", "--mode"})
        operands = _extract_positional_operands(args, flags_with_value=flags_val)
        if prog_name in {"chmod", "chown"} and operands:
            operands = operands[1:]  # skip mode/owner positional
        if not operands:
            return f"{prog_name} missing target operands"
        recursive = prog_name in {"chmod", "chown"} and any(
            a in {"-R", "--recursive"} for a in args
        )
        for op in operands:
            hit = _operand_conflicts_with_locked(
                op, cwd=cwd, root=root, include_ancestors=recursive
            )
            if hit is not None:
                return hit
        return None

    if prog_name == "sed":
        return (
            "sed commands (including -i) can write arbitrary files or run shell commands "
            "via scripts and are blocked under PR #32 lock"
        )

    # 6. Constrained policy: fail closed on any unclassified command whose effects are unknown
    return f"unclassified Bash command '{prog_name}' cannot be verified against PR #32 lock"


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
        hit = _bash_targets_locked_file(command, cwd=cwd, root=root)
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
