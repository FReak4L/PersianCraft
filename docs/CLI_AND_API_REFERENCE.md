# PersianCraft Studio — CLI & REST API Reference (`v2.2.0`)

**Version 2.2.0** · HADS-Aligned Interface Specification · All 9 CLI Commands & 43 FastAPI Endpoints

## AI Manifest

- **Purpose:** Ground-truth reference for every `persiancraft` CLI subcommand/flag/exit code, `persiancraft-mcp` CLI flags, and every HTTP route exposed by `persiancraft.api.app:create_app`.
- **Read `[SPEC]` blocks** for exact flag names, defaults, HTTP methods, paths, and auth requirements.

---

## 1. CLI Entrypoints & Lazy Cold-Start Contract

**[SPEC]**
`pyproject.toml` exposes two console scripts:
- `persiancraft` -> `persiancraft.cli:main` (strictly lazy cold-start; verified in CI via `-X importtime` not to import `fastapi`, `pydantic`, `httpx`, `uvicorn`, `argon2`, `sqlite3`, `persiancraft.pipeline.runner`, `skia`, or `scenedetect` at import time).
- `persiancraft-mcp` -> `persiancraft.mcp_server:main` (requires optional extra `mcp`: `fastmcp>=4.2.9,<5.0.0`).

### 1.1 `persiancraft` Subcommands (All 9 Commands)

| Command | Purpose | Arguments & Defaults |
|---|---|---|
| `init-db` | Initialize SQLite WAL schema & migrations | *(none)* |
| `health` | Print JSON studio health, plugins, resources & ledger | *(none)* |
| `plugins` | List all 27 registered plugins across 9 `PluginKind` protocols | *(none)* |
| `estimate` | Zero-spend ElevenLabs/audio credit estimate | `--text` (`''`), `--model` (`'eleven_v4_turbo'`), `--sfx-sec` (`None`), `--music-sec` (`None`), `--scribe-sec` (`None`), `--promo` (`1.0`) |
| `smoke-test-elevenlabs` | Single-line live ElevenLabs synthesis probe (respects legacy voice sunset guard) | `--voice-id` *(required)*, `--text` (`'سلام دنیا، تست کوتاه فارسی.'`), `--allow-legacy` (`False`) |
| `render` | Run pipeline, dry-run, still preview, or `cols x rows` contact sheet | `--project` *(required)*, `--aspect` (`9:16\|16:9\|1:1\|4:5`, `None`), `--execute` (`False`), `--dry-run` (`False`), `--preview-frames` (`None`), `--contact-sheet` (`None`), `--output` (`None`), `--expected-max-credits` (`0`), `--stitch-prosody` / `--no-stitch-prosody` (`False`), `--job-id` (`None`) |
| `preview-worker` | Isolated split-worker queue processor for previews/contact sheets | `--once` (`False`), `--poll-ms` (`150`), `--max-jobs` (`None`), `--queue-dir` (`None`), `--purge-stale-seconds` (`3600.0`) |
| `verify-receipt` | Gate 4 cryptographic & verdict verification of `qa_receipt.json` | `receipt_path` *(positional)*, `--expected-artifact` (`None`) |
| `materialize-plates` | Route & materialize VideoGen shot manifest plates into Video CAS | `manifest_path` *(positional)*, `--project` *(required)*, `--output-dir` *(required)*, `--profile` (`4gb_safe\|6gb_studio`, `'6gb_studio'`), `--no-qa` (`False`), `--poll-timeout` (`900.0`), `--poll-base` (`2.0`), `--allow-legacy-cas-regeneration` (`False`) |

### 1.2 `persiancraft render` Deterministic Exit Codes

**[SPEC]**
Locked by `tests/test_agent_surface.py::test_cli_render_exit_codes_match_help`:

| Exit Code | Error Codes / Meaning |
|---|---|
| `0` | Success (`video_ready` or preview/dry-run completed cleanly) |
| `2` | `linter_failed` (HTTP `422` deterministic linter ERROR) |
| `3` | `preflight_rejected` / `expected_max_credits_exceeded` (HTTP `409` spend/approval guard) |
| `4` | `qa_critic_failed` (`422`), `media_qa_failed` (`422`), or `live_render_failed` (`500`) |

### 1.3 `persiancraft-mcp` Server CLI

**[SPEC]**
```bash
# Default stdio transport (Claude Code / Claude Desktop)
.venv/bin/persiancraft-mcp

# Hardened loopback Streamable HTTP transport (rejects non-loopback --host)
export PERSIANCRAFT_MCP_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"
.venv/bin/persiancraft-mcp --transport streamable-http --host 127.0.0.1 --port 8765
```

### 1.4 Common CLI Examples

```bash
.venv/bin/persiancraft init-db
.venv/bin/persiancraft health
.venv/bin/persiancraft estimate --text "سلام دنیا، تست کوتاه فارسی" --model eleven_v4_turbo --sfx-sec 1.5 --promo 1.0
.venv/bin/persiancraft render --project demo_project --aspect 9:16 --contact-sheet 3x2
.venv/bin/persiancraft verify-receipt data/renders/demo_project/qa_receipt.json
.venv/bin/persiancraft preview-worker --once
```

---

## 2. REST API Architecture & Authentication (`persiancraft/api/`)

**[SPEC]**
Run locally on loopback only:

```bash
.venv/bin/uvicorn persiancraft.api.app:create_app --factory --host 127.0.0.1 --port 8765 --workers 1
```

- **Auth & Sessions (`routers/auth.py`, `deps.py`):** Argon2id password verification (`PERSIANCRAFT_ADMIN_USERNAME` + `PERSIANCRAFT_ADMIN_PASSWORD_HASH`), HMAC-signed session cookies (`PERSIANCRAFT_SESSION_SECRET`), persistent revocation store (`revoke_session_token`), and CSRF protection on state-mutating endpoints.
- **Middleware & Error Handling (`app.py`, `errors.py`):**
  - `_ObservabilityASGIMiddleware`: Records structured JSON access logs, Prometheus metrics, and HTTP `499` on client disconnect (`http.disconnect`) rather than false `500`.
  - `CircuitBreakerOpenError` -> HTTP `503` + integer `Retry-After`.
  - Pydantic `ValidationError` -> HTTP `422`.
  - `SecurityViolationError` / `CreditGovernorError` / `ProjectNotFoundError` / `MissingProjectReferenceError` -> structured JSON envelopes with machine-readable `code`.
- **Root / Operational Endpoints:**
  - `GET /` — Mobbin-informed RTL Web Studio SPA (`persiancraft/web/index.html`).
  - `GET /metrics` — Prometheus metrics exposition (loopback-restricted behind Caddy).
  - `GET /openapi.json`, `GET /docs`, `GET /redoc` — OpenAPI 3.1 schema (fuzzed via Schemathesis v4 in tests).

---

## 3. Complete REST API Endpoint Catalog (43 Routes Across 9 Routers)

**[SPEC]**

### 3.1 Health, System & Operations (`routers/health.py`)

| Method | Path | Handler | Purpose |
|---|---|---|---|
| `GET` | `/api/v1/health` | `health` | Liveness check + version & runtime profile |
| `GET` | `/api/v1/health/ready` | `health_ready` | Deep readiness (SQLite WAL, directories, plugins, governor) |
| `GET` | `/api/v1/system/resources` | `system_resources` | Live RAM, disk, PSI `avg10`, and BiRefNet admission status |
| `POST` | `/api/v1/system/kill-switch` | `toggle_kill_switch` | Enable/disable emergency cloud synthesis kill switch |
| `POST` | `/api/v1/system/backup` | `trigger_backup` | Trigger atomic SQLite WAL backup into `backups/` |

### 3.2 Authentication (`routers/auth.py`)

| Method | Path | Handler | Purpose |
|---|---|---|---|
| `GET` | `/api/v1/auth/session` | `get_session` | Inspect active authenticated session & CSRF token |
| `POST` | `/api/v1/auth/login` | `login` | Authenticate via Argon2id credentials -> signed session cookie |
| `POST` | `/api/v1/auth/logout` | `logout` | Revoke active session token in persistent DB revocation store |

### 3.3 Projects, Composition, Linting, Preflight & Uploads (`routers/projects.py`)

| Method | Path | Handler | Purpose |
|---|---|---|---|
| `GET` | `/api/v1/projects` | `list_projects` | List saved projects |
| `PUT` | `/api/v1/projects/{project_id}` | `upsert_project` | Create or update `ProjectSpecV1` (enforces UTS #55 spoofing block) |
| `GET` | `/api/v1/projects/{project_id}` | `get_project` | Fetch canonical `ProjectSpecV1` |
| `DELETE` | `/api/v1/projects/{project_id}` | `delete_project` | Delete project record |
| `POST` | `/api/v1/projects/{project_id}/compose` | `compose_project_layers` | Compile deterministic `CompositionGraphV1` (0 spend) |
| `POST` | `/api/v1/projects/{project_id}/lint` | `lint_project` | Run 17+23-rule `ProjectLinter` (0 spend) |
| `POST` | `/api/v1/projects/{project_id}/preflight` | `preflight_estimate` | Dry-run credit & cost estimate (0 spend) |
| `POST` | `/api/v1/projects/{project_id}/export-plan` | `build_export_plan` | Generate multi-platform publish sheets & timeline summary |
| `POST` | `/api/v1/projects/persian-preview` | `persian_preview` | Live dual-track Persian normalization, ZWNJ, BiDi & tone preview |
| `POST` | `/api/v1/projects/{project_id}/assets/upload` | `upload_project_asset` | Fail-closed upload with magic-byte MIME & size verification |

### 3.4 Jobs & Pipeline Execution (`routers/jobs.py`)

| Method | Path | Handler | Purpose |
|---|---|---|---|
| `POST` | `/api/v1/jobs/projects/{project_id}/run` | `run_project_pipeline` | Execute dry-run or live pipeline run (enforces `412` hero gate & credit cap) |
| `GET` | `/api/v1/jobs/{job_id}/steps` | `get_job_steps` | Fetch persisted per-stage `JobStage` step ledger |
| `GET` | `/api/v1/jobs/{job_id}/events` | `stream_job_events` | Stream job progress events |

### 3.5 Plugins & Catalog (`routers/plugins.py`)

| Method | Path | Handler | Purpose |
|---|---|---|---|
| `GET` | `/api/v1/plugins` | `list_plugins` | List all 27 registered plugin manifests & statuses |
| `GET` | `/api/v1/plugins/health` | `plugins_health` | Run `healthcheck()` across all registered plugins |
| `GET` | `/api/v1/plugins/catalog` | `plugins_catalog` | List available themes, genre capsules, tones, scenes & plugins |
| `PATCH` | `/api/v1/plugins/{plugin_id}` | `configure_plugin` | Hot-configure plugin priority, enablement, or config patch |

### 3.6 Brand Kits & Ad Campaigns (`routers/brand_kits.py`, `routers/campaigns.py`)

| Method | Path | Handler | Purpose |
|---|---|---|---|
| `GET` | `/api/v1/brand-kits` | `list_brand_kits` | List stored `BrandKitSpec` items |
| `PUT` | `/api/v1/brand-kits/{kit_id}` | `upsert_brand_kit` | Create/update Brand Kit (watermark, default overlays, safe zone) |
| `GET` | `/api/v1/brand-kits/{kit_id}` | `get_brand_kit` | Fetch Brand Kit by ID |
| `DELETE` | `/api/v1/brand-kits/{kit_id}` | `delete_brand_kit` | Delete Brand Kit |
| `GET` | `/api/v1/ad-campaigns` | `list_ad_campaigns` | List active & scheduled `AdCampaignSpec` items |
| `PUT` | `/api/v1/ad-campaigns/{campaign_id}` | `upsert_ad_campaign` | Create/update sponsor/ad campaign (date window, ducking dB) |
| `GET` | `/api/v1/ad-campaigns/{campaign_id}` | `get_ad_campaign` | Fetch Ad Campaign by ID |
| `DELETE` | `/api/v1/ad-campaigns/{campaign_id}` | `delete_ad_campaign` | Delete Ad Campaign |
| `GET` | `/api/v1/overlay-presets` | `get_overlay_presets` | Return built-in overlay presets from `config/overlay_presets.json` |

### 3.7 Audio, Pronunciation Dictionary & Credits (`routers/audio.py`)

| Method | Path | Handler | Purpose |
|---|---|---|---|
| `GET` | `/api/v1/pronunciation-dict` | `list_pron_dict` | List custom Persian pronunciation dictionary entries |
| `POST` | `/api/v1/pronunciation-dict` | `upsert_pron_dict` | Add or update pronunciation alias/IPA rule |
| `DELETE` | `/api/v1/pronunciation-dict/{term}` | `delete_pron_dict` | Remove pronunciation dictionary entry |
| `GET` | `/api/v1/credits/summary` | `credits_summary` | Return live Credit Governor ledger summary (daily/job/reserved/committed) |

### 3.8 VideoGen Providers & Reconciliation (`routers/video_providers.py`)

| Method | Path | Handler | Purpose |
|---|---|---|---|
| `GET` | `/api/v1/video-providers/catalog` | `list_video_providers_catalog` | List all 5 VideoGen providers, models, pricing & modes |
| `POST` | `/api/v1/video-providers/probe` | `probe_video_provider` | Health/capability probe for a VideoGen provider |
| `POST` | `/api/v1/video-providers/quote` | `quote_video_request` | Single-shot USD/credit quote (supports FLUX Schnell arbitrage) |
| `POST` | `/api/v1/video-providers/quote-manifest` | `quote_manifest_preflight` | Multi-beat shot manifest cost-per-second routing quote (0 spend) |
| `POST` | `/api/v1/video-providers/reconcile-unknown` | `reconcile_unknown_outcome_route` | Reconcile fail-closed `UNKNOWN_OUTCOME` VideoGen ledger rows |
