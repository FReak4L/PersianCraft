# Claude Code & Multi-Agent Ecosystem Guide (`persiancraft-mcp`)

**Version 2.2.0** · HADS-Aligned Specification · Claude Code, Claude Desktop & Agent Harness Reference

## AI Manifest

- **Purpose:** Canonical setup, tool contract, resource map, progressive-disclosure hierarchy, and safety constitution for Claude Code, Claude Desktop, Cursor, and any MCP-capable agent operating PersianCraft Studio.
- **Read `[SPEC]` blocks** for exact `.mcp.json` configuration, all 11 MCP tool signatures, all 3 MCP resources, and error-recovery codes.
- **Related constitutions:** [`CLAUDE.md`](../CLAUDE.md), [`AGENTS.md`](../AGENTS.md), [`TIERS.md`](../TIERS.md), and [`.claude/skills/persiancraft-architect/SKILL.md`](../.claude/skills/persiancraft-architect/SKILL.md).

---

## 1. Progressive Disclosure Surface (Claude Code Native)

**[SPEC]**
PersianCraft organizes agent context across four non-overlapping tiers so Claude pays minimal context load while retaining full rigor:

| Layer | File / URI | Loaded When | Ownership |
|---|---|---|---|
| **1. Repo Constitution** | [`CLAUDE.md`](../CLAUDE.md) | Automatically by Claude Code at session start | Exact build/test/lint commands, mental model, locked invariants, context pointers |
| **2. Harness-Neutral Workflow** | [`AGENTS.md`](../AGENTS.md) | Any coding/director agent (Claude, Codex, Gemini) | 6-step video creation golden path + minimal code-change rules |
| **3. On-Demand Architect Skill** | [`.claude/skills/persiancraft-architect/SKILL.md`](../.claude/skills/persiancraft-architect/SKILL.md) + `references/*.md` | Triggered when editing/auditing `persiancraft/`, `renderer/`, `deploy/`, `evals/` | 5-stage contract-first audit funnel, SQLite/CAS/VideoGen/Blender invariants, regression matrix |
| **4. Live MCP Instructions & Resources** | `persiancraft-mcp` server (`persiancraft://docs/*`) | Connected MCP session | Live 11-tool surface + `agent-workflow`, `video-md`, `tiers` resources |

---

## 2. Installing & Connecting `persiancraft-mcp`

**[SPEC]**
The core installation remains strictly `7` runtime packages. Install the optional `mcp` extra (`fastmcp>=4.2.9,<5.0.0`, 0 OSV advisories) only where agent orchestration runs:

```bash
uv sync --locked --extra mcp
# or pip:
pip install 'persiancraft-studio[mcp]'
```

### 2.1 Stdio Transport (Default — Claude Code / Claude Desktop)

Add to project-local `.mcp.json` or reference [`.agents/mcp_config.json.example`](../.agents/mcp_config.json.example):

```json
{
  "mcpServers": {
    "persiancraft": {
      "command": ".venv/bin/persiancraft-mcp",
      "args": []
    }
  }
}
```

Or register directly with Claude Code CLI:

```bash
claude mcp add persiancraft -- "$(pwd)/.venv/bin/persiancraft-mcp"
```

### 2.2 Hardened Loopback Streamable HTTP Transport

`persiancraft-mcp --transport streamable-http` refuses any non-loopback `--host` and wraps ASGI traffic with `LoopbackAuthOriginASGIMiddleware` (constant-time Bearer token comparison via `PERSIANCRAFT_MCP_TOKEN`, loopback-only `Host` DNS-rebinding guard, and loopback-only `Origin` CSRF guard):

```bash
export PERSIANCRAFT_MCP_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"
.venv/bin/persiancraft-mcp --transport streamable-http --host 127.0.0.1 --port 8765
```

### 2.3 Isolated Read-Only ElevenLabs Discovery MCP (Optional)

[`.agents/mcp_config.json.example`](../.agents/mcp_config.json.example) defines an optional project-local `elevenlabs_readonly` MCP entry strictly limited to read-only discovery tools (`search_voices`, `get_voice`, `list_models`, `get_user_subscription`, `list_pronunciation_dictionaries`) with all spend tools explicitly disabled (`text_to_speech`, `text_to_dialogue`, `sound_generation`, `voice_clone`, `delete_voice`). All paid TTS MUST flow through PersianCraft's 2-phase Credit Ledger, kill-switch, and Audio CAS over REST.

---

## 3. Complete 11-Tool MCP Reference (`persiancraft.mcp_server.TOOL_NAMES`)

**[SPEC]**
Every tool enforces safe zero-spend defaults (`approve_hero=False`, `expected_max_credits=0`, `execute_render=False`) and returns structured error payloads containing `error.code` and `error.details.hint`.

| # | Tool | Key Parameters (with Safe Defaults) | Spend | Primary Output / Gate |
|---|---|---|---|---|
| 1 | `project_create_or_update` | `video_md=None`, `spec_json=None`, `project_id=None`, `capsule_id=None` | `0` | Normalized `project_id`, `video_md`, `input_repairs` |
| 2 | `rework_beat` | `project_id`, `beat_id`, `display_text=None`, `tts_text=None`, `target_duration_ms=None`, `scene_type=None`, `scene_props=None`, `visual_mode=None`, `transition_in=None`, `stitch_prosody=False`, `expected_updated_at=None` | `0` | Optimistic-concurrency single-beat patch preserving untouched Audio CAS keys |
| 3 | `project_lint` | `project_id`, `aspect_ratio=None`, `live_run=True` | `0` | Deterministic `passed`, `issues[]` (`rule_id`, `severity`) |
| 4 | `estimate_credits` | `project_id`, `promo_mult=1.0`, `aspect_ratio=None`, `stitch_prosody=False` | `0` | `credits_estimated` + live Credit Governor ledger summary |
| 5 | `preview_frame` | `project_id`, `timestamps_ms='0'`, `aspect_ratio=None`, `frame_format='jpeg'`, `jpeg_quality=85` | `0` | Rendered or queued still preview frame path(s) |
| 6 | `preview_contact_sheet` | `project_id`, `cols=3`, `rows=2`, `aspect_ratio=None`, `frame_format='jpeg'`, `jpeg_quality=85` | `0` | `contact_sheet_path` bound to project digest for visual approval |
| 7 | `approve_and_render` | `project_id`, `approve_hero=False`, `contact_sheet_path=None`, `note=None`, `dry_run=False`, `execute_render=False`, `aspect_ratio=None`, `expected_max_credits=0`, `promo_mult=1.0`, `include_clean_plate=False`, `include_hook_ab=False`, `stitch_prosody=False` | Gated | `video_ready`, `rendered_mp4_path`, `qa_receipt_path`, `credits_spent`, `next_action` |
| 8 | `render_multi_aspect` | `project_id`, `aspect_ratios=None`, `dry_run=False`, `execute_render=False`, `hero_approved=False`, `expected_max_credits=0`, `promo_mult=1.0`, `stitch_prosody=False` | `0` extra on aspects 2–4 | Sequential multi-aspect renders reusing Audio CAS; `all_videos_ready` |
| 9 | `export_nle_and_platforms` | `project_id`, `aspect_ratio=None` | `0` | Publish sheets (`youtube_shorts`, `instagram_reels`, `tiktok`, `aparat`, `telegram_channel`), disclosure checklists, structured timeline summary |
| 10 | `catalog_list` | `kind='all'` (`'all'\|'themes'\|'capsules'\|'plugins'\|'tones'\|'scenes'\|'schema'`) | `0` | Live canonical IDs (never invent IDs) |
| 11 | `studio_health` | `receipt_path=None` | `0` | Plugin health, credit ledger, kill switch, RAM/disk, runtime profile, plus optional Gate 4 `receipt_verification` (`ok` + `problems`) |

---

## 4. Exposed MCP Resources (`AGENT_DOC_RESOURCES`)

**[SPEC]**

| Resource URI | Disk Source | Purpose |
|---|---|---|
| `persiancraft://docs/agent-workflow` | [`persiancraft/agent_docs/agent_workflow.md`](../persiancraft/agent_docs/agent_workflow.md) | 6-step golden video creation workflow & error recovery table |
| `persiancraft://docs/video-md` | [`persiancraft/agent_docs/video_md.md`](../persiancraft/agent_docs/video_md.md) | Full `VIDEO.md` grammar + 6 tested examples (one per genre capsule) |
| `persiancraft://docs/tiers` | [`persiancraft/agent_docs/tiers.md`](../persiancraft/agent_docs/tiers.md) (byte-identical to [`TIERS.md`](../TIERS.md)) | Model-tier authority boundaries & QA receipt verification rules |

---

## 5. Six-Step Golden Production Loop & Model-Tier Policy

**[SPEC]**
1. `catalog_list(kind="capsules")` — pick a verified capsule, theme, tone, and scene set.
2. `project_create_or_update(video_md=..., capsule_id=...)` — inspect `input_repairs`.
3. `project_lint(project_id)` — iterate with `rework_beat` until `passed: true` (`0` ERROR issues).
4. `preview_contact_sheet(project_id)` — inspect the generated `3x2` image visually (`0` credits).
5. `estimate_credits(project_id)` — obtain explicit user approval on `credits_estimated`.
6. `approve_and_render(project_id, approve_hero=true, contact_sheet_path=..., expected_max_credits=<approved>, execute_render=true)` — done ONLY when `video_ready: true` and `qa_receipt.json` verifies `verdict: "PASS"`.

**Model-Tier Authority Boundaries (Summary of [`TIERS.md`](../TIERS.md)):**
- **Small / fast models (Flash, Haiku, Flash-Lite):** May run lint/render/receipt checks and quote verbatim tool metrics; may **never** invent metrics, judge visual taste, approve a hero contact sheet, decide license status, or raise spend caps.
- **Frontier models (Opus, Sonnet, Gemini Pro):** May interpret quoted metrics and approve a hero contact sheet **only** by citing the real `contact_sheet_path` and verified QA receipt; may **never** spend above the user-approved estimate.
- **Human operator:** Final authority on visual taste, license edge cases, and credit budget increases.

---

## 6. Deterministic Error Codes & Agent Recovery Matrix

**[SPEC]**

| `error.code` | Cause | Required Agent Action |
|---|---|---|
| `linter_failed` | One or more ERROR linter rules triggered | Call `project_lint`, patch affected beat(s) via `rework_beat`, re-lint |
| `hero_approval_required` | Live synthesis attempted without digest-bound hero approval (`HTTP 412`) | Call `preview_contact_sheet`, inspect image, retry with `approve_hero=true` & `contact_sheet_path` |
| `contact_sheet_required` | `approve_hero=true` supplied without a real studio-produced contact sheet | Pass the exact `contact_sheet_path` returned by `preview_contact_sheet` |
| `expected_max_credits_exceeded` | Estimated spend exceeds `expected_max_credits` | Stop, present exact estimate from `hint` to user, retry only after user approval |
| `kill_switch_active` / `quota_cap_exceeded` | Global kill switch enabled or daily/job cap reached | Stop immediately and notify operator |
| `qa_critic_failed` | Pre-render deterministic QA critic blocked export | Read `details.issues`, fix project spec, re-lint |
| `media_qa_failed` | Gate 4 post-render FFmpeg/FFprobe QA receipt returned `FAIL` | Read `details.media_qa_failed_ids`, resolve audio/video/caption violation, re-render |
| `split_render_worker_required` | API/MCP node has `PERSIANCRAFT_SPLIT_RENDER_WORKER=true` | Inform operator to run `persiancraft preview-worker` or `persiancraft-render@<job>.service` |
| `concurrency_conflict` | `rework_beat` `expected_updated_at` stale | Reload latest project revision and retry `rework_beat` |

**[BUG] `studio_health(receipt_path=...)` verification check**
- **Symptom:** Checking only top-level `ok: true` on `studio_health` can miss receipt verification failures.
- **Fix:** Always inspect both `receipt_verification.ok` (`True`) and `receipt_verification.problems` (`[]`), and note that `receipt_path` is strictly restricted to canonical `data_dir` / `data_dir/renders` with allowlisted filenames (`qa_receipt*.json`, `*.qa.json`, `<= 256 KiB`).
