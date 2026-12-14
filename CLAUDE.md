# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Common Commands

Use Python 3.12+ inside `.venv` (`uv sync --locked --extra dev`, add `--extra mcp` for `persiancraft-mcp`):

```bash
# Single test / targeted suite (always offline, $0.00 spend)
.venv/bin/pytest tests/test_agent_surface.py -v
.venv/bin/pytest tests/test_v72_phase3_tier2_optin_modules.py -k pictex -v

# Full CI-equivalent quality gates (exact pinned versions)
uv lock --check --python 3.12
uvx ruff==0.17.7 check .
uvx ty==1.4.0 check persiancraft --python .venv/bin/python
uvx zizmor==1.33.1 .github/workflows/
uvx vulture==2.16 persiancraft scripts tests --min-confidence 100 --sort-by-size
cmp -s TIERS.md persiancraft/agent_docs/tiers.md

# Scoped (>=85%) and global (>=80%) branch coverage + 22 golden Persian evals
.venv/bin/pytest -v --cov=persiancraft.providers.video_gen --cov=persiancraft.api.routers.video_providers --cov=persiancraft.providers.render.plate_mux --cov-branch --cov-fail-under=85 tests/video_gen tests/test_track_b_render_cdp_ffmpeg.py tests/test_track_b_render_ass_cdp.py tests/test_cutaway_plate_and_ass.py
.venv/bin/pytest -m "not slow" -q --cov=persiancraft --cov-branch --cov-fail-under=80
.venv/bin/python -m evals.harness --trials 3

# Node 22 renderer syntax check + dry-run
find renderer \( -path '*/node_modules' -o -name '.*' \) -prune -o -type f \( -name '*.mjs' -o -name '*.js' \) -print0 | xargs -0 -n1 node --check

# Lazy CLI cold-start check (must not import fastapi/pydantic/httpx/sqlite3/skia/scenedetect)
.venv/bin/python -X importtime -c "import persiancraft.cli, sys; bad = sorted(m for m in sys.modules if m in {'fastapi','pydantic','httpx','uvicorn','argon2','sqlite3','skia','scenedetect'}); assert not bad, bad"
```

On CPU-constrained 4–6 GiB hosts, set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ORT_NUM_THREADS=1` and run heavy test suites serially (never `pytest -n auto`).

## Big-Picture Architecture (`v2.2.0`)

PersianCraft Studio is a standalone, modular, Persian-first multi-aspect video engine (`9:16`, `16:9`, `1:1`, `4:5`) targeting hardened 4–6 GiB CPU-only VPS hosts (`7` core Python runtime deps, `0` npm runtime deps).

- **Dual-Track Dataflow (`persiancraft/core/domain.py`, `persiancraft/pipeline/runner.py`):** Every `BeatSpec` separates visual `display_text` (RTL Persian + SI/digits) from spoken `tts_text` (verbalized numbers, explicit kasra, max 2 audio tags). `token_crosswalk` maps synthesis timestamps back to display words (`WordTimelineV1`) across a 14-state `JobStage` FSM (`DRAFT` -> `EXPORTED` / `FAILED`).
- **9-Protocol Plugin Kernel & HookBus (`persiancraft/core/plugins.py`, `hooks.py`, `providers/builtin.py`):** `PluginRegistry` hot-swaps 27 built-in plugins across 9 `@runtime_checkable` `PluginKind` protocols (`director`, `voice`, `aligner`, `media`, `overlay`, `audio_master`, `render`, `qa_critic`, `export`), coordinated by 8 async `HookEvent` points.
- **3 Render Backends (`persiancraft/providers/render/`):** Zero-Chrome `video_plate` + libass `ass_captions` (primary low-RAM path), unified Chrome CDP `cdp_transparent` (`renderer/engine/cdp_pipe.mjs` + 10 pure-ESM scenes), and opt-in Skia `pictex_pill` (single `image2pipe` stream). Hybrid Pattern A/B (`ffmpeg_spec.py`) splices GOP-aligned plates without re-encoding untouched bodies.
- **Dual CAS & Fail-Closed Financial Control (`persiancraft/core/cas.py`, `ledger.py`, `db.py`, `providers/video_gen/cas.py`):** Block-Level Audio CAS (Block 0 hook isolated from body blocks; 1 TTS synthesis serves all 4 aspect ratios) and byte-hashed Video CAS sit beside SQLite WAL (`autocommit=True`, `BEGIN IMMEDIATE`) and a 2-phase Credit Ledger (`RESERVED` -> `COMMITTED` / `RELEASED` / `UNKNOWN_OUTCOME`).
- **Zero-Trust Security & Gate 4 QA (`persiancraft/core/security.py`, `governor.py`, `pipeline/media_qa.py`):** Off-loop DNS-pinned `ssrf_safe_fetch` (`follow_redirects=False`), isolated archival DNS pool (`media/adapters.py`), Argon2id sessions, `systemd-creds` precedence, live RAM/PSI/disk `ResourceGovernor`, and SHA-256 tamper-evident `qa_receipt.json` required for `video_ready: true`.

## Locked Repo Invariants

- **Core dependencies:** Exactly `7` runtime dependencies in `pyproject.toml`; optional extras `dev`, `mcp` (`fastmcp>=4.2.9,<5.0.0`), `cutaway` (`skia-python>=144.1`), `nlp-onnx`. Keep `uv.lock` synchronized (`uv lock --check`).
- **Locked counts & parity:** `PluginKind` = 9; MCP `TOOL_NAMES` = 11 (`persiancraft-mcp`); `config/linter_rules.json` `"rules"` = 17 (`canonical_rule_ids` = 23); `TIERS.md` and `persiancraft/agent_docs/tiers.md` MUST stay byte-identical.
- **Release ownership:** `release-please` owns version bumps (`pyproject.toml`, `persiancraft/__init__.py`, `.release-please-manifest.json`) and `CHANGELOG.md`. Use Conventional Commits; never hand-edit `CHANGELOG.md`.
- **Permanently removed surfaces (never re-introduce):** `OpenTimelineExportProvider`/`.otio`/`.fcpxml`, `master.py:build_smart_pacing_filter`, `jenca.py`, `ava82m_tts.py`, `elevenlabs_{dubbing,mcp,music,qa_scribe}.py`, direct `httpcore` imports.
- **Zero spend in tests:** Every unit/contract/CI test runs strictly offline (`synthesis_kill_switch=True`, mocked HTTP/subprocess). `tests/test_agent_surface.py` and `tests/test_v20_wave4_docs_and_3d_contract.py` lock agent and README contracts.

## Context Pointers (Load Only What Your Task Needs)

| When your task involves... | Read this file first |
|---|---|
| Operating PersianCraft via MCP/CLI to create videos | [`AGENTS.md`](AGENTS.md) and [`persiancraft/agent_docs/agent_workflow.md`](persiancraft/agent_docs/agent_workflow.md) |
| Model-tier authority & QA receipt reporting rules | [`TIERS.md`](TIERS.md) |
| Architecting, auditing, or hardening `persiancraft/` | [`.claude/skills/persiancraft-architect/SKILL.md`](.claude/skills/persiancraft-architect/SKILL.md) |
| Master docs map & Living Docs Governance roles | [`docs/INDEX.md`](docs/INDEX.md) |
| System architecture, FSM, plugins, CAS, render paths | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/c4/c4-architecture.md`](docs/c4/c4-architecture.md) |
| Claude Code / Desktop MCP setup & all 11 MCP tools | [`docs/CLAUDE_ECOSYSTEM.md`](docs/CLAUDE_ECOSYSTEM.md) |
| Granular capabilities (NLP, VideoGen, TTS, SFX, Tier-2) | [`docs/CAPABILITIES_CATALOG.md`](docs/CAPABILITIES_CATALOG.md) |
| Every CLI command/flag & all 43 REST API endpoints | [`docs/CLI_AND_API_REFERENCE.md`](docs/CLI_AND_API_REFERENCE.md) |
| 17+23 linter rules, Gate 4 QA, 22 evals, env vars, ops | [`docs/SECURITY_QA_AND_OPERATIONS.md`](docs/SECURITY_QA_AND_OPERATIONS.md) |
| Offline GPU Blender 3D cutaway plate ingestion | [`docs/OFFLINE_3D_BLENDER_WORKFLOW.md`](docs/OFFLINE_3D_BLENDER_WORKFLOW.md) |
