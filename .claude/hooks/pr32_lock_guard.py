#!/usr/bin/env python3
"""Fail-closed Claude Code PreToolUse hook enforcing PR #32 release-please file lock.

Blocks (exit code 2) any file edit or Bash command that targets (or cannot be proven
safe against) the 5 repo-root release-please files while PR #32 is open:
  - pyproject.toml
  - uv.lock
  - .release-please-manifest.json
  - CHANGELOG.md
  - persiancraft/__init__.py

Any malformed input, unverified command, or unexpected error fails CLOSED (exit code 2).
"""

from __future__ import annotations

import fnmatch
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
LOCKED_ANCESTOR_DIRS_FOLDED: frozenset[str] = frozenset(
    {
        ".",
        *{
            posixpath.dirname(p).casefold()
            for p in LOCKED_ROOT_PATHS
            if posixpath.dirname(p)
        },
    }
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


def _glob_matches_locked(
    raw_pattern: str, *, cwd: Path, root: Path, include_ancestors: bool
) -> str | None:
    cleaned = raw_pattern.strip().replace("\\", "/")
    if not cleaned:
        return "empty glob pattern"
    p = Path(cleaned)
    if not p.is_absolute():
        p = cwd / p
    norm_abs = posixpath.normpath(p.as_posix())
    root_posix = posixpath.normpath(root.as_posix())
    if norm_abs == root_posix:
        rel_pat = "."
    elif norm_abs.startswith(f"{root_posix}/"):
        rel_pat = norm_abs[len(root_posix) + 1 :]
    else:
        # Pattern with wildcards outside root could still traverse back in via symlinks
        return f"wildcard operand '{raw_pattern}' cannot be safely resolved"
    rel_pat_folded = rel_pat.casefold()
    for locked in sorted(LOCKED_ROOT_PATHS):
        if fnmatch.fnmatchcase(locked.casefold(), rel_pat_folded):
            return f"{raw_pattern} (matches locked {locked})"
    if include_ancestors:
        for anc in sorted(LOCKED_ANCESTOR_DIRS_FOLDED):
            if fnmatch.fnmatchcase(anc, rel_pat_folded):
                return f"{raw_pattern} (matches protected ancestor '{anc}')"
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
    if "$" in cleaned or "`" in cleaned or cleaned.startswith("~"):
        return f"unresolved shell expansion operand '{operand}'"
    if any(ch in cleaned for ch in _GLOB_CHARS):
        return _glob_matches_locked(
            cleaned, cwd=cwd, root=root, include_ancestors=include_ancestors
        )
    rel = _canonical_repo_rel(cleaned, cwd=cwd, root=root)
    if rel is None:
        return None
    return _is_locked_or_ancestor(rel, include_ancestors=include_ancestors)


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

    # Direct destination check (for mv/cp overwriting a locked file or moving over an ancestor dir)
    dest_hit = _operand_conflicts_with_locked(
        dest, cwd=cwd, root=root, include_ancestors=sources_mutated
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
            if any(ch in src for ch in _GLOB_CHARS) or "$" in src or "`" in src:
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


def _is_safe_uvx_check(args: list[str]) -> bool:
    idx = 0
    while idx < len(args) and args[idx].startswith("-"):
        if args[idx] in {"--from", "--with", "--python", "-p"}:
            idx += 2
        else:
            idx += 1
    if idx >= len(args):
        return False
    tool_spec = args[idx]
    rest = args[idx + 1 :]
    tool_name = re.split(r"[=<>!~@]", tool_spec, maxsplit=1)[0].strip().lower()
    if tool_name == "ruff":
        if "check" not in rest:
            return False
        return not any(
            a in {"--fix", "--unsafe-fixes", "--fix-only", "-o", "--output-file"}
            or a.startswith("--output-file=")
            for a in rest
        )
    if tool_name == "ty":
        return "check" in rest
    if tool_name == "zizmor":
        return "--fix" not in rest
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
    prog_name = posixpath.basename(prog).lower()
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
            return None
        if has_redirection:
            return f"mutating git {subcmd} with redirection cannot be verified"
        if subcmd in _GIT_DIR_MUTATING_SUBCMDS:
            operands = _extract_positional_operands(subargs)
            if not operands:
                return f"git {subcmd} missing target operands"
            if subcmd == "mv":
                return _check_copy_or_move_targets(
                    operands, cwd=cwd, root=root, dest_dir_override=None, sources_mutated=True
                )
            for op in operands:
                hit = _operand_conflicts_with_locked(op, cwd=cwd, root=root, include_ancestors=True)
                if hit is not None:
                    return hit
            return None
        if subcmd in _GIT_PATH_MUTATING_SUBCMDS:
            if subcmd == "add" and any(a in {"-A", "--all", "-u", "--update"} for a in subargs):
                return "git add --all/--update could stage locked files"
            operands = _extract_positional_operands(
                subargs, flags_with_value=frozenset({"-s", "--source"})
            )
            if not operands:
                return f"git {subcmd} without explicit safe path operands cannot be verified"
            for op in operands:
                hit = _operand_conflicts_with_locked(op, cwd=cwd, root=root, include_ancestors=True)
                if hit is not None:
                    return hit
            return None
        return f"unclassified git subcommand '{subcmd}' cannot be verified"

    # 4. Known read-only verification / QA commands (no redirections)
    if not has_redirection:
        if prog_name == "pytest":
            return None
        if prog_name == "node" and "--check" in args and not any(
            a in {"-e", "--eval", "-p", "--print"} for a in args
        ):
            return None
        if prog_name == "ruff" and "check" in args and not any(
            a in {"--fix", "--unsafe-fixes", "--fix-only", "-o", "--output-file"}
            or a.startswith("--output-file=")
            for a in args
        ):
            return None
        if prog_name == "ty" and "check" in args:
            return None
        if prog_name == "zizmor" and "--fix" not in args:
            return None
        if prog_name == "uvx" and _is_safe_uvx_check(args):
            return None
        if (
            prog_name in {"python", "python3"}
            and len(args) >= 2
            and args[0] == "-m"
            and args[1] in {"evals.harness", "pytest"}
        ):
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
        in_place = any(a == "-i" or a.startswith("-i") or a.startswith("--in-place") for a in args)
        if not in_place:
            return "non-in-place sed command cannot be statically verified against file writes"
        has_script_flag = any(a in {"-e", "-f", "--expression", "--file"} for a in args)
        operands = _extract_positional_operands(
            args, flags_with_value=frozenset({"-e", "-f", "--expression", "--file"})
        )
        file_args = operands if has_script_flag else operands[1:]
        if not file_args:
            return "sed -i missing file operands"
        for op in file_args:
            hit = _operand_conflicts_with_locked(op, cwd=cwd, root=root, include_ancestors=True)
            if hit is not None:
                return hit
        return None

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
