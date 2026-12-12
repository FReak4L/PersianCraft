# AGENTS.md

Guide for AI agents working with this repository. Two jobs, two sections.

## 1. Making videos with PersianCraft Studio

Use the MCP server (`persiancraft-mcp`), the CLI (`persiancraft`) or the API. Follow the
golden workflow in [`persiancraft/agent_docs/agent_workflow.md`](persiancraft/agent_docs/agent_workflow.md);
it is also served to MCP clients as server instructions and as the resource
`persiancraft://docs/agent-workflow`.

1. `catalog_list(kind="capsules")`
2. `project_create_or_update(video_md=..., capsule_id=...)`, grammar in
   [`persiancraft/agent_docs/video_md.md`](persiancraft/agent_docs/video_md.md)
   (resource `persiancraft://docs/video-md`, one tested example per capsule)
3. `project_lint(project_id)` until `passed` is true
4. `preview_contact_sheet(project_id)` and look at it
5. `estimate_credits(project_id)` and get the user's OK on the cost
6. `approve_and_render(project_id, approve_hero=true, contact_sheet_path=..., expected_max_credits=..., execute_render=true)`

A video is finished only when the result has `video_ready: true`. Quote tool output; never
invent ids, metrics or QA results. On errors follow `error.details.hint`. Model-tier authority
boundaries are defined in [`TIERS.md`](TIERS.md) (`persiancraft://docs/tiers`).

Safe defaults you can rely on: `expected_max_credits=0` (no spend), `approve_hero=false`,
dry runs spend nothing, and hero approval needs a real contact sheet produced by the studio.

## 2. Changing the code

- Python 3.12, `.venv`. Tests: `python -m pytest -q` (all must pass). Lint: `ruff check .`.
- Golden evals: `python -m evals.harness --trials 1` must exit 0.
- Every behaviour change needs a test. Keep diffs small; prefer defaults, schema and docs over new
  subsystems. No secrets in code, logs or tests; no network in tests.
- The agent surface is locked by `tests/test_agent_surface.py` (safe defaults, documented tools,
  error hints, tested examples). Update it together with any tool change.
- Conventional Commits; release-please writes `CHANGELOG.md` (do not edit it by hand).
