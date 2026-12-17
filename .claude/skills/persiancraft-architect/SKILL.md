---
name: persiancraft-architect
description: >
  Architect, audit, refactor, and harden FReak4L/PersianCraft Studio modules while enforcing locked
  repo invariants, zero-credit verification, and release-please release purity. Make sure to use
  this skill whenever working inside `persiancraft/`, `scripts/blender_cutaway/`, `renderer/`,
  `deploy/`, `migrations/`, `evals/`, or `.github/workflows/`, or when handling `video_gen`,
  `plate_bridge`, `ass_captions`, `media_qa`, `mcp_server`, `CreditLedger`, `Settings`,
  `CodeRabbit` regressions, or release hygiene—even if the user does not explicitly mention
  "architecture". Do not use for unrelated repositories outside PersianCraft Studio.
allowed-tools:
  - Read
  - Grep
  - Glob
  - Edit
  - MultiEdit
  - Write
  - Bash(git diff *)
  - Bash(git status *)
  - Bash(git log *)
  - Bash(uvx ruff==0.17.7 check *)
  - Bash(uvx ty==1.4.0 check *)
  - Bash(uvx zizmor==1.33.1 *)
  - Bash(.venv/bin/pytest *)
  - Bash(.venv/bin/python -m evals.harness *)
  - Bash(node --check *)
  - Bash(cmp *)
  - Bash(grep *)
---

# PersianCraft Architect

Follow this 5-stage contract-first workflow on every change to `FReak4L/PersianCraft`. Never add
PyPI dependencies (`httpx` + Python 3.12+ stdlib only), never fabricate file paths, line numbers,
or QA metrics, and leave version bumps and `CHANGELOG.md` exclusively to `release-please`.

## Locked Repo Invariants (Verify Before Any Edit)
1. **Release-Please Ownership (`v2.2.0` released)**: `v2.2.0` is shipped on `main`; `release-please`
   remains the sole writer of version bumps and release metadata across `persiancraft/__init__.py`,
   `.release-please-manifest.json`, and `CHANGELOG.md` (do not hand-edit version bumps or
   changelogs in feature PRs). When changing dependencies in `pyproject.toml`, keep `uv.lock`
   synchronized via `uv lock` and verify with `uv lock --check` / `uv sync --locked`.
2. **Locked Registry Counts**: `PluginKind` = exact 9-member `StrEnum`; MCP `TOOL_NAMES` = exact 11
   tools (including `rework_beat`); `config/linter_rules.json` `"rules"` = exact 17 entries
   (`canonical_rule_ids` = 23).
3. **Doc Parity**: `TIERS.md` and `persiancraft/agent_docs/tiers.md` remain byte-identical.
4. **Subject-Agnostic Core**: `persiancraft/` and `scripts/blender_cutaway/` contain zero
   subject-specific hardcoding (all subject assets live under `projects/<slug>/`).
5. **Network & Financial Safety**: Zero direct `httpcore` imports; `follow_redirects=False` on
   every authenticated call; fail-closed URL allowlists; never call `ledger.release()` after
   `dispatch_started = True` (`UNKNOWN_OUTCOME` only).
6. **Zero Live Cloud Spend in Tests**: All unit, contract, and CI tests run strictly offline
   (`synthesis_kill_switch=True`, mocked HTTP/subprocess).

## Progressive Disclosure References (Load ONLY What Matches Current Task)
- **Locked Contracts, SQLite WAL & CAS**: `references/invariants.md` (`${CLAUDE_SKILL_DIR}/references/invariants.md`)
- **Dec-2026 VideoGen Providers, WAI Ledger & SSRF**: `references/provider-contracts.md` (`${CLAUDE_SKILL_DIR}/references/provider-contracts.md`)
- **Blender 4.3–5.3, libass 0.17.4 Captions & Gate 4 QA**: `references/blender-and-captions.md` (`${CLAUDE_SKILL_DIR}/references/blender-and-captions.md`)
- **V6 CodeRabbit Regression Matrix (PRs #27–#37, `v2.1.0` Baseline)**: `references/coderabbit-regression-matrix.md` (`${CLAUDE_SKILL_DIR}/references/coderabbit-regression-matrix.md`)
- **Full `v2.2.0` Docs & Capability Index**: `docs/INDEX.md` (CLI/API, Claude Ecosystem, Capabilities Catalog, Security/QA/Ops)

## Mandatory 5-Stage Execution Funnel
1. **Read-Only Contract Discovery**: Inspect live target files/symbols, `git status`, and the
   matching `references/*.md` file(s) before writing a single line. Never assume a line number or
   previous summary without reading live disk.
2. **Failing Acceptance Test First (Vertical Slice)**: Write focused atomic test(s) encoding the
   exact behavioral invariant at public seams. Run and confirm the test fails for the right reason.
3. **Minimal Surgical Edit**: Apply the smallest clean diff along existing architectural seams.
   Never build parallel pipelines or speculative abstractions.
4. **Asymmetric Diff-Only Falsification Audit**: Inspect `git diff` alone (ignoring prior
   reasoning) across two axes — **Standards** (security, types, release hygiene) and **Spec**
   (missing/softened invariants) — actively trying to falsify each change.
5. **Verbatim Gate Proof**: Run `ruff==0.17.7`, `ty==1.4.0`, `zizmor==1.33.1`, `vulture==2.16`,
   lazy CLI `-X importtime`, scoped (`>= 85%`) + global (`>= 80%`) `pytest --cov-branch`, full
   `node --check`, `evals.harness`, `TIERS.md` parity, and zero-`httpcore` guard; report exact
   commands, exit codes, and counts. Stop on any breach.
