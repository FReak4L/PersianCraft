# AGENTS.md

Guide for AI agents working with this repository. Two jobs, two sections.
Claude Code users and repo maintainers should also consult [`CLAUDE.md`](CLAUDE.md) and the full
documentation index at [`docs/INDEX.md`](docs/INDEX.md).

## 1. Making videos with PersianCraft Studio

Use the MCP server (`persiancraft-mcp`, 11 tools), the CLI (`persiancraft`) or the API. Follow the
golden workflow in [`persiancraft/agent_docs/agent_workflow.md`](persiancraft/agent_docs/agent_workflow.md);
it is also served to MCP clients as server instructions and as the resource
`persiancraft://docs/agent-workflow`.

1. `catalog_list(kind="capsules")`
2. `project_create_or_update(video_md=..., capsule_id=...)`, grammar in
   [`persiancraft/agent_docs/video_md.md`](persiancraft/agent_docs/video_md.md)
   (resource `persiancraft://docs/video-md`, one tested example per capsule)
3. `project_lint(project_id)` until `passed` is true (use `rework_beat` to surgically patch a
   single beat while keeping untouched Audio CAS blocks cached)
4. `preview_contact_sheet(project_id)` and look at it
5. `estimate_credits(project_id)` and get the user's OK on the cost
6. `approve_and_render(project_id, approve_hero=true, contact_sheet_path=..., expected_max_credits=..., execute_render=true)`

A video is finished only when the result has `video_ready: true`. Quote tool output; never
invent ids, metrics or QA results. On errors follow `error.details.hint`. Model-tier authority
boundaries are defined in [`TIERS.md`](TIERS.md) (`persiancraft://docs/tiers`).

Safe defaults you can rely on: `expected_max_credits=0` (no spend), `approve_hero=false`,
dry runs spend nothing, and hero approval needs a real contact sheet produced by the studio.
See [`docs/CLAUDE_ECOSYSTEM.md`](docs/CLAUDE_ECOSYSTEM.md) for complete MCP tool schemas and
Claude Code / Desktop setup.

## 2. Changing the code

- Python 3.12+, `.venv`. Tests: `python -m pytest -q` (all must pass). Lint: `uvx ruff==0.17.7 check .`.
- Typecheck & dead code: `uvx ty==1.4.0 check persiancraft --python .venv/bin/python` and
  `uvx vulture==2.16 persiancraft scripts tests --min-confidence 100`.
- Golden evals: `python -m evals.harness --trials 1` must exit 0.
- Every behaviour change needs a test. Keep diffs small; prefer defaults, schema and docs over new
  subsystems. No secrets in code, logs or tests; no network in tests.
- The agent and README surfaces are locked by `tests/test_agent_surface.py` and
  `tests/test_v20_wave4_docs_and_3d_contract.py`. Update them together with any tool/doc contract change.
- Conventional Commits; `release-please` writes `CHANGELOG.md` (do not edit it by hand).
