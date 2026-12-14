# PersianCraft Studio (`v2.2.0`)

[![Release](https://img.shields.io/badge/release-v2.2.0-blue)](https://github.com/FReak4L/PersianCraft/releases/tag/persiancraft-studio-v2.2.0)
[![Python](https://img.shields.io/badge/python-%3E%3D3.12-3776AB)](pyproject.toml)
[![Core Deps](https://img.shields.io/badge/core%20deps-7%20Python%20%7C%200%20npm-2ea44f)](pyproject.toml)
[![Claude Code](https://img.shields.io/badge/Claude%20Ecosystem-CLAUDE.md%20%7C%2011--Tool%20MCP%20%7C%20Skills-7C3AED)](docs/CLAUDE_ECOSYSTEM.md)

**PersianCraft Studio** is a standalone, modular, Persian-first multi-aspect video studio engine (`9:16`, `16:9`, `1:1`, `4:5`) engineered to run reliably on a hardened **4–6 GiB CPU-only VPS** (`<70 MiB` idle control plane, **7 core runtime Python dependencies**, **0 npm runtime dependencies**, **$0.00 offline TDD**).

Built natively for both human creators and the **Claude Code / MCP agentic ecosystem** ([`CLAUDE.md`](CLAUDE.md), [`AGENTS.md`](AGENTS.md), [`TIERS.md`](TIERS.md), [`.claude/skills/persiancraft-architect/`](.claude/skills/persiancraft-architect/SKILL.md), and an optional **11-tool `persiancraft-mcp`** server via `fastmcp>=4.2.9,<5.0.0`), `v2.2.0` delivers:

- **Zero-Chrome `video_plate` + RTL `libass` rendering**, a unified **Chrome CDP stage** with **10 pure-ESM scene plugins**, an opt-in **Skia `pictex_pill`** single-`image2pipe` caption renderer, and **Hybrid Pattern A/B** closed-GOP assembly.
- **27 hot-swappable plugins** across **9 `@runtime_checkable` `PluginKind` protocols** + an **8-event `HookBus`**, including a **5-provider cost-per-second VideoGen router** (`blender_local`, `wavespeed`, `fal`, `higgsfield`, `runpod_comfy` + `$0.003` FLUX Schnell I2V arbitrage).
- **Persian-first linguistics & audio:** dual-track beats (`display_text` + `tts_text`), 4 Kurdish/Urdu look-alike & closed-class ZWNJ normalization, optional ONNX Ezafe prediction, **5 Persian tone presets**, ElevenLabs `eleven_v4_turbo`/`eleven_v4` + offline local fallbacks (`PiperFarsiProvider`, `TinyAvaPreviewProvider`, `HumanDeepFilterProvider`, `FasterWhisperStableTsAligner`, `mms_q8_onnx`, SQLite FTS5 `SfxVault`, 2-pass `-14 LUFS` stereo mastering).
- **Zero-Waste Financial & Quality Gates:** **`BEFORE_TTS_SPEND` 1-Hero-Shot Approval Gate** (`3x2` contact sheet), Block-Level Audio CAS (1 synthesis serves all 4 aspects at `0` extra TTS credits), byte-hashed Video CAS with `@character` sheets, 17+23-rule `ProjectLinter`, **Gate 4 SHA-256 tamper-evident `qa_receipt.json`**, and **22 deterministic Persian golden evals**.

---

## Architecture Overview (`v2.2.0`)

```mermaid
flowchart TD
  IN["VIDEO.md / 6 Genre Capsules / Web Studio / persiancraft-mcp (11 tools) / 43-Route API"] --> DIR["PluginKind.DIRECTOR: MarkdownVideoDirector -> ProjectSpecV1 (+ @character)"]
  DIR --> LINT["17+23-Rule ProjectLinter: RTL Hygiene + Kurdish/Urdu/ZWNJ + Safe Zones + TASL"]
  LINT --> HERO["BEFORE_TTS_SPEND 1-Hero-Shot Gate: cdp_pipe.mjs --contact-sheet 3x2 (0 Credits)"]
  HERO -->|"HTTP 412 until SQLite BEGIN IMMEDIATE digest approval"| TTS["ElevenLabs v4/v4_turbo + Piper/TinyAva/Mic + Audio CAS (1 Synthesis = 4 Aspects)"]
  TTS --> VGEN["5-Provider Cost/s VideoGen Router (Wavespeed/Fal/Higgsfield/RunPod/Blender) + Video CAS"]
  VGEN --> STAGE["3 Render Paths: Zero-Chrome video_plate+ASS | Chrome CDP (10 ESM Scenes, 9 DTCG Themes) | Opt-in Skia pictex_pill"]
  STAGE --> FFM["Single-Pass Rec. 709 libx264 (0.5s Closed GOP) + 2-Pass -14 LUFS Stereo + FTS5 SfxVault"]
  FFM --> QA["Gate 4 Media QA -> SHA-256 qa_receipt.json (video_ready: true)"]
  QA --> EXP["PluginKind.EXPORT: MultiPlatformExportProvider (YT Shorts/16:9, Reels, TikTok, Aparat, Telegram, C2PA >= 2.1)"]
  BLENDER["Offline GPU Workstation: EL4CTEO/rust-blender-mcp (Apache-2.0)"] -.->|"Pre-rendered PNG/WebP/MP4 -> CAS (Zero Render-Time RPC)"| STAGE
```

---

## Documentation Map (Progressive Disclosure)

Every fact has **one canonical owner** across the repository so humans and AI agents load only what they need (see [`docs/INDEX.md`](docs/INDEX.md)):

| Audience / Need | Canonical Document |
|---|---|
| **Master Index & Governance** | [docs/INDEX.md](docs/INDEX.md) — Diátaxis map, Living Docs roles, CI contract tests |
| **Claude Code Root Guide** | [CLAUDE.md](CLAUDE.md) — Exact commands, mental model, invariants, context pointers |
| **Agent Golden Path & Tiers** | [AGENTS.md](AGENTS.md) · [TIERS.md](TIERS.md) · [persiancraft/agent_docs/agent_workflow.md](persiancraft/agent_docs/agent_workflow.md) · [persiancraft/agent_docs/video_md.md](persiancraft/agent_docs/video_md.md) |
| **Claude & 11-Tool MCP Guide** | [docs/CLAUDE_ECOSYSTEM.md](docs/CLAUDE_ECOSYSTEM.md) — `.mcp.json`, all 11 tools, 3 resources, error hints, `.claude/skills/persiancraft-architect/` |
| **Deep System Architecture** | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/c4/c4-architecture.md](docs/c4/c4-architecture.md) · [GLOSSARY.md](GLOSSARY.md) |
| **Exhaustive Capabilities Catalog** | [docs/CAPABILITIES_CATALOG.md](docs/CAPABILITIES_CATALOG.md) — Every subsystem, 27 plugins, NLP, VideoGen, Tier-2 opt-ins, Taste Profiler |
| **CLI & REST API Reference** | [docs/CLI_AND_API_REFERENCE.md](docs/CLI_AND_API_REFERENCE.md) — All 9 CLI commands/flags/exit codes & all 43 FastAPI endpoints |
| **Security, QA, Env Vars & Ops** | [docs/SECURITY_QA_AND_OPERATIONS.md](docs/SECURITY_QA_AND_OPERATIONS.md) · [SECURITY.md](SECURITY.md) — 17+23 lint rules, Gate 4 QA, 22 evals, 38 env vars |
| **Offline GPU 3D Blender Lane** | [docs/OFFLINE_3D_BLENDER_WORKFLOW.md](docs/OFFLINE_3D_BLENDER_WORKFLOW.md) — Zero Blender on VPS; GPU workstation -> CAS ingest |
| **Architecture Decision Records** | [ADR-001](docs/adr/ADR-001-dual-elevenlabs-protocol.md) · [ADR-002](docs/adr/ADR-002-persian-v4-and-v4-turbo.md) · [ADR-003](docs/adr/ADR-003-block-cas-and-hook-ab.md) · [ADR-004](docs/adr/ADR-004-pcm24k-zero-drift-and-aac-editlist.md) · [ADR-005](docs/adr/ADR-005-loadcredential-and-credit-governor.md) · [ADR-006](docs/adr/ADR-006-composable-overlay-and-ad-engine.md) |
| **Deployment & Config Templates** | [.env.example](.env.example) · [deploy/persiancraft-api.service](deploy/persiancraft-api.service) · [deploy/persiancraft-render@.service](deploy/persiancraft-render@.service) · [deploy/Caddyfile.snippet](deploy/Caddyfile.snippet) · [.agents/mcp_config.json.example](.agents/mcp_config.json.example) |

---

## Core `v2.2.0` Capabilities

### 1. Multi-Aspect Rendering from 1 Voice Synthesis

One synthesis populates Block-Level Audio CAS (with Block 0 Hook isolated from Body blocks), letting you render all **4 aspect ratios** with **0 extra TTS credits** on aspects 2–4:

| Aspect Ratio | Canvas (`W x H`) | Safe-Zone Profiles (`config/safe_zones.json`) | Primary Destinations |
| :--- | :--- | :--- | :--- |
| **`9:16`** | `1080x1920` | `universal`, `youtube_shorts`, `instagram_reels`, `tiktok`, `triple_safe` | YouTube Shorts, Instagram Reels, TikTok |
| **`16:9`** | `1920x1080` | `youtube_16x9`, `aparat_16x9` | YouTube Long-Form, **Aparat** |
| **`1:1`** | `1080x1080` | `square_1x1` | **Telegram Channel**, Square Feed |
| **`4:5`** | `1080x1350` | `instagram_feed_4x5` | Instagram Feed, Product Showcases |

### 2. 10 Pure-ESM Scene Plugins (`renderer/scenes/`, 0 npm deps)

All scenes run deterministically via `__PERSIANCRAFT_SEEK__` with pure-ESM physics (`spring.mjs`, `eye_fsm.mjs`, `ik2bone.mjs`) and Persian cursive-safe RTL animation (word/grapheme/transform/opacity/stroke only — never per-character opacity splits):

| Scene Plugin | Best For | Visual Mechanism |
| :--- | :--- | :--- |
| `blueprint_puppet` | Technical explainers | Schematic blueprint grid + optional 2D lip-synced narrator rig |
| `kinetic_typo` | Viral hooks, quotes, manifestos | High-impact RTL display typography + active-word highlight |
| `photo_kenburns` | Documentary & editorial B-roll | Allowlisted still plate with smooth deterministic pan/zoom |
| `split_compare` | Before/after, product vs. rival | Responsive split-panel comparison with animated divider |
| `data_kpi_chart` | Finance, crypto, macro briefings | Animated KPI counters, bars, and sparklines |
| `whiteboard_stroke` | Educational walkthroughs | Procedural SVG `stroke-dashoffset` line art |
| `depth_cutout` | Text-behind-speaker reels | 3-layer parallax (`z` cutout above giant Persian RTL headline) |
| `code_walkthrough` | Developer tutorials & AI demos | Syntax-focused code card with line spotlight & terminal callout |
| `comic_drama` | Illustrated storytelling | Multi-panel framed ink artwork with dramatic speech beats |
| `product_showcase` | E-commerce & launch reels | Hero product plate, spec badges, and Persian pricing card |

### 3. 9 W3C DTCG `ThemePackV2` Niches & 6 Declarative Genre Capsules

`persiancraft/core/themes.py` validates W3C DTCG v2.0 style packs and auto-upcasts v1.0 packs into sanitized `--sc-*` CSS custom properties with CSS-injection guards.

- **9 Style Packs (`config/style_packs/*.json`):** `blueprint_puppet`, `cutaway`, `cutaway_studio`, `editorial_noir_gold`, `fintech_terminal`, `manhwa_ink_comic`, `retro_desk`, `swiss_minimal_paper`, `terminal_obsidian`.
- **6 Genre Capsules (`config/genre_capsules/*.json`):**

| Capsule ID | Default Style Pack | Default Aspect | Default Use Case |
| :--- | :--- | :--- | :--- |
| `persian_explainer` | `blueprint_puppet` | `9:16` | Persian whiteboard & technical Shorts explainers |
| `cutaway_explainer` | `cutaway_studio` | `9:16` | Mechanical & engineering 3D cutaway explainers |
| `finance_data` | `fintech_terminal` | `16:9` | Macro, crypto, and quantitative data briefings |
| `editorial_news` | `editorial_noir_gold` | `9:16` | High-contrast editorial news dispatches & essays |
| `comic_story` | `manhwa_ink_comic` | `9:16` | Illustrated comic-drama storytelling |
| `product_showcase` | `swiss_minimal_paper` | `4:5` | Clean product comparison & launch showcases |

- **Lossless `VIDEO.md` Director (`MarkdownVideoDirector`):** Round-trips human- and agent-readable Markdown frontmatter + `## Beat` sections directly to and from canonical `ProjectSpecV1` without PyYAML.

### 4. End-to-End Studio Subsystems & Opt-In Tier-2 Modules

| Subsystem | Verified `v2.2.0` Implementation |
| :--- | :--- |
| **1-Hero-Shot Approval Gate** | When enabled via `PipelineRunOptions(require_hero_approval=True)`, `spec.extensions["require_hero_approval"] = True` (default on all 6 Genre Capsules), or a `HookEvent.BEFORE_TTS_SPEND` subscriber, live cloud synthesis blocks with HTTP `412` (`hero_approval_required`, `0` credits spent) until a `3x2` contact sheet is approved and bound to the project revision digest via atomic SQLite `BEGIN IMMEDIATE`. Projects leaving `require_hero_approval` disabled proceed directly. |
| **Persian NLP, Tones & RTL Captions** | Dual-track beats (`display_text` + `tts_text`), Arabic + 4 Kurdish/Urdu look-alike & closed-class ZWNJ normalization, optional ONNX Ezafe (`nlp-onnx` extra), 5 tone presets (`conversational_tehrani`, `fast_viral_explainer`, `suspense_dramatic`, `sarcastic_genz`, `newsreader_doc`), `ass_captions` RTL word-order + `CalloutRTL` + configurable `BackPlate` + `bold_outline` scrim, and opt-in Skia `caption_renderer="pictex_pill"` (Path A `skia-python>=144.1`, single deadline-enforced `image2pipe` stream). |
| **Voice, Local Fallbacks & Audio Master** | ElevenLabs REST (`eleven_v4_turbo`/`eleven_v4`, SFX v3, pronunciation sync) + commercial-safe local fallbacks (`PiperFarsiProvider`, `TinyAvaPreviewProvider`, `HumanDeepFilterProvider`/`DeepFilterNet3`, `SileroVadSegmenter`, pre-alignment `silenceremove`, `FasterWhisperStableTsAligner`, `mms_q8_onnx`), SQLite FTS5 CC0 `SfxVault` + stereo `sfx_bus`, and 2-pass `-14 LUFS` / `TP=-1.5` stereo `loudnorm` mastering. |
| **5-Provider VideoGen Router & Characters** | Cost-per-second routing across `blender_local`, `wavespeed`, `fal`, `higgsfield`, and `runpod_comfy` with `$0.003` FLUX Schnell I2V arbitrage, normalized Video CAS, `CharacterSheetSpec`/`@character` byte-hashed continuity, `VideoGenBulkheads`, `SlidingWindowRateLimiter`, and WAI 3-state ledger isolation. |
| **Offline Icons, Matting & Brand Packs** | `VectorMotionProvider` offline `@iconify/json` + `resvg` PNG rasterization (`0` Chrome); isolated still-only ONNX matting (`modnet` Apache-2.0 on `4gb_safe`, `birefnet-general-lite` MIT on `6gb_studio`, `enable_cpu_mem_arena=False`, `bria-rmbg-2.0` blocked); Zero-Trust Brand Pack `.zip` (`brand_pack.py`, 7 archive guards); and reference visual `taste_profiler.py`. |
| **Tier-2 Option #5 Opt-Ins (0 Overhead Off)** | Strictly opt-in (`0 MiB` RAM / `0 ms` CPU when disabled): `auto-editor` talking-head pre-tightener (`pre_tighten_talking_head_video`), `DRAFT`-only batched LLM proofreader (`proofread_draft_beats_batched`), Openverse/Wikimedia CC0 archival stills (`ArchivalCc0MediaSource` with isolated 2-worker DNS pool + TASL), zero-Chrome `ThorVgLottieSidecar`, and `PySceneDetect` shot-pacing audit (`measure_scene_pacing`). |
| **Multi-Platform Export, QA & Web Studio** | `MultiPlatformExportProvider` emits publish sheets & C2PA >= 2.1 / EU AI Act Art. 50 checklists for `youtube_shorts`, `instagram_reels`, `tiktok`, **Aparat** (`aparat`), and **Telegram Channel** (`telegram_channel`, 1024-char ZWNJ-safe caption), and `export_nle_and_platforms` returns those publish sheets with a structured timeline summary; Gate 4 `run_media_qa` writes tamper-evident SHA-256 `qa_receipt.json` (with `caption_eof_overrun` & ASS/HUD safe-zone overlap checks); RTL Mobbin-informed Web Studio (`persiancraft/web/index.html`). |
| **Offline 3D Asset Lane** | Zero Blender/Rust on VPS. Render plates offline on a GPU workstation with Apache-2.0 `EL4CTEO/rust-blender-mcp` -> verified CAS / `UserUploadMediaProvider` ingestion. See [docs/OFFLINE_3D_BLENDER_WORKFLOW.md](docs/OFFLINE_3D_BLENDER_WORKFLOW.md). |

*(Full module-by-module specification: [docs/CAPABILITIES_CATALOG.md](docs/CAPABILITIES_CATALOG.md).)*

---

## Claude Code Ecosystem & 11-Tool `persiancraft-mcp` Server

The core installation stays lean at **7 runtime dependencies** (`fastapi`, `uvicorn`, `pydantic`, `pydantic-settings`, `httpx`, `argon2-cffi`, `defusedxml`). Install the optional MCP extra (`fastmcp>=4.2.9,<5.0.0`, 0 OSV advisories) only when connecting Claude Code, Claude Desktop, or director agents:

```bash
uv sync --locked --extra mcp
# or pip:
pip install 'persiancraft-studio[mcp]'
```

Run over `stdio` (default) or hardened loopback `streamable-http` guarded by `LoopbackAuthOriginASGIMiddleware` (constant-time Bearer token via `PERSIANCRAFT_MCP_TOKEN`, loopback-only `Host` DNS-rebinding guard, and loopback-only `Origin` CSRF guard):

```bash
# Default stdio transport (register in Claude Code: claude mcp add persiancraft -- .venv/bin/persiancraft-mcp)
.venv/bin/persiancraft-mcp

# Hardened loopback Streamable HTTP transport (refuses non-loopback --host)
export PERSIANCRAFT_MCP_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"
.venv/bin/persiancraft-mcp --transport streamable-http --host 127.0.0.1 --port 8765
```

### Exposed MCP Tools (`persiancraft.mcp_server.TOOL_NAMES`)

| # | Tool Name | Purpose |
| :--- | :--- | :--- |
| 1 | `project_create_or_update` | Create or update a `ProjectSpecV1` from `VIDEO.md` or canonical JSON |
| 2 | `rework_beat` | Surgically patch a single beat while preserving untouched Audio CAS block keys |
| 3 | `project_lint` | Run the 17+23-rule deterministic `ProjectLinter` (RTL, TASL, safe zones) |
| 4 | `estimate_credits` | Zero-spend dry-run credit estimate + live Credit Governor ledger summary |
| 5 | `preview_frame` | Render/queue zero-credit preview frames at millisecond timestamps |
| 6 | `preview_contact_sheet` | Render/queue a zero-credit `cols x rows` hero contact sheet (`3x2`) |
| 7 | `approve_and_render` | Atomically record hero approval and run the full modular render pipeline |
| 8 | `render_multi_aspect` | Render multiple aspect ratios sequentially reusing Audio CAS (`0` extra TTS credits) |
| 9 | `export_nle_and_platforms` | Export YouTube/Reels/TikTok/Aparat/Telegram publish sheets, disclosure checklists, and a structured timeline summary |
| 10 | `catalog_list` | Inspect available themes, genre capsules, plugins, tones, scenes, and schema |
| 11 | `studio_health` | Return plugin health, credit ledger summary, resources, runtime profile, and Gate 4 receipt verification |

### Built-In Agent Surfaces (Any Model Tier)

- **Repository Constitution:** [`CLAUDE.md`](CLAUDE.md) (Claude Code) and [`AGENTS.md`](AGENTS.md) (harness-neutral).
- **MCP Resources:** `persiancraft://docs/agent-workflow` (6-step golden path), `persiancraft://docs/video-md` (`VIDEO.md` grammar + 6 tested capsule examples), and `persiancraft://docs/tiers` (model-tier authority boundaries, byte-identical to [`TIERS.md`](TIERS.md)).
- **Architect Skill Package:** [`.claude/skills/persiancraft-architect/SKILL.md`](.claude/skills/persiancraft-architect/SKILL.md) + 4 progressive `references/*.md` files.
- **Safety Defaults:** `approve_hero=false`, `expected_max_credits=0`, hero approval requires a studio-generated contact sheet, every error returns `error.details.hint`, and renders report `video_ready: true` only when a playable MP4 passes Gate 4 Media QA. See [docs/CLAUDE_ECOSYSTEM.md](docs/CLAUDE_ECOSYSTEM.md).

---

## Quickstart (Local Development)

Requires **Python >= 3.12**, **`uv`**, **Node 22** (renderer checks), and **FFmpeg** on `PATH`.

```bash
git clone https://github.com/FReak4L/PersianCraft.git
cd PersianCraft

# 1. Sync locked runtime + dev dependencies (add --extra mcp / --extra cutaway / --extra nlp-onnx as needed)
uv sync --locked --extra dev

# 2. Create local untracked .env from template (never commit .env!)
cp .env.example .env
python3 -c "import secrets; print(secrets.token_hex(32))"

# 3. Run full offline test suite with branch coverage gate & 22 deterministic golden evals
.venv/bin/pytest -m "not slow" -q --cov=persiancraft --cov-branch --cov-fail-under=80
.venv/bin/python -m evals.harness --trials 3
```

Run the API server & Web Studio locally (loopback only, structured JSON logs):

```bash
.venv/bin/uvicorn persiancraft.api.app:create_app --factory --host 127.0.0.1 --port 8765 --workers 1
```

Inspect CLI commands (9 subcommands, lazy cold-start), generate a zero-credit `3x2` contact sheet, verify a QA receipt, or scrape loopback metrics:

```bash
.venv/bin/persiancraft --help
.venv/bin/persiancraft health
.venv/bin/persiancraft render --project demo_project --aspect 9:16 --contact-sheet 3x2
.venv/bin/persiancraft verify-receipt data/renders/demo_project/qa_receipt.json
.venv/bin/persiancraft-mcp --help
curl -fsS http://127.0.0.1:8765/metrics | head -n 20
```

*(Full CLI flags, exit codes & all 43 REST endpoints: [docs/CLI_AND_API_REFERENCE.md](docs/CLI_AND_API_REFERENCE.md).)*

---

## Modular 9-Contract Plugin System & HookBus

PersianCraft separates core orchestration from replaceable implementations through **9 runtime-checkable `Protocol` contracts** in `persiancraft/core/plugins.py` (27 built-in plugins registered via `providers/builtin.py`):

| # | `PluginKind` | Protocol | Responsibility |
| :--- | :--- | :--- | :--- |
| 1 | `director` | `DirectorProvider` | Script, `VIDEO.md` round-trip, and dual-track Persian beat handoff |
| 2 | `voice` | `VoiceProvider` | Credit estimation & TTS synthesis (ElevenLabs REST + local fallbacks) |
| 3 | `aligner` | `AlignerProvider` | `token_crosswalk` -> `WordTimelineV1` (Native, Faster-Whisper, MMS Q8) |
| 4 | `media` | `MediaProvider` | Fail-closed asset ingestion, Iconify/resvg, ONNX matting, TASL & 5 VideoGen providers |
| 5 | `overlay` | `OverlayProvider` | Watermarks, sponsor banners, ads, QR, CTA, lower-thirds, captions, HTML |
| 6 | `audio_master` | `AudioMasterProvider` | 2-pass `-14.0 LUFS` / `TP=-1.5` stereo mastering, BGM & ad ducking |
| 7 | `render` | `RenderBackend` | `CompositionGraphV1` -> zero-Chrome `video_plate`, Chrome CDP, or `pictex_pill` |
| 8 | `qa_critic` | `QACriticProvider` | Safe-zone, WCAG contrast, RTL orthography & compliance critic |
| 9 | `export` | `ExportPublishProvider` | Multi-platform publish sheets (YouTube, Reels, TikTok, Aparat, Telegram, C2PA) & timeline summary |

### Registering a Custom Plugin & Lifecycle Hook

```python
from persiancraft.core.domain import OverlayLayerSpec, PluginKind, PluginManifest
from persiancraft.core.hooks import HookBus, HookEvent
from persiancraft.core.plugins import PluginRegistry


class BrandBadgeOverlayPlugin:
    manifest = PluginManifest(
        id="custom_brand_badge",
        kind=PluginKind.OVERLAY,
        name="Custom Animated Brand Badge",
        version="1.0.0",
        priority=40,  # Lower number = higher priority
        ram_budget_mb=32,
        capabilities=["watermark", "lower_third"],
    )

    def healthcheck(self) -> dict[str, object]:
        return {"ok": True}

    def supported_layer_types(self) -> list[str]:
        return ["watermark", "lower_third"]

    def build_render_descriptor(self, layer: OverlayLayerSpec) -> dict[str, object]:
        return {"plugin": self.manifest.id, "layer_id": layer.id, "opacity": layer.opacity}


registry = PluginRegistry()
registry.register(BrandBadgeOverlayPlugin())
registry.configure("custom_brand_badge", priority=20, config_patch={"theme": "dark"})

bus = HookBus()

async def inject_audit_tag(payload: dict) -> dict:
    payload.setdefault("tags", []).append("studio-reviewed")
    return payload

bus.subscribe(HookEvent.BEFORE_COMPOSE_LAYERS, "audit_tagger", inject_audit_tag, priority=50)
```

---

## Hardware & RAM Profiles (`4gb_safe` vs `6gb_studio`)

Set `PERSIANCRAFT_RUNTIME_PROFILE` in `.env` or your systemd unit (`config/runtime_profiles.json`):

| Setting | `4gb_safe` | `6gb_studio` (Default) | Notes |
| :--- | :--- | :--- | :--- |
| `PERSIANCRAFT_RUNTIME_PROFILE` | `4gb_safe` | `6gb_studio` | Switches x264 threads/lookahead & still matting profile |
| Dual-unit `systemd` (`api` / `render@`) | `950M` / `2.3G` | `1.6G` / `3.2G` | Enforced via cgroup v2 (`OOMPolicy=stop`) |
| `x264_threads` / `x264_rc_lookahead` | `2` / `20` | `3` / `30` | Active keys in `config/runtime_profiles.json` |
| Still Matting Default (`commercial_matting`) | `modnet` (Apache-2.0) | `birefnet-general-lite` (MIT) | Configured in `config/plugins.json` (`enable_cpu_mem_arena=False`) |
| `PERSIANCRAFT_MIN_FREE_RAM_MIB` | `400` | `400` | Resource Governor minimum free RAM floor |
| `PERSIANCRAFT_BIREFNET_MIN_FREE_RAM_GIB` | `3.2` | `2.6` | `birefnet-general-lite` admitted only above floor |

---

## Hardened Zero-Trust Production Deployment

1. **Seal Secrets with `systemd-creds`** (zero plaintext keys on disk; `$CREDENTIALS_DIRECTORY` takes precedence over env/`.env`):
   ```bash
   sudo install -d -m 0700 /etc/credstore.encrypted
   printf '%s' '<YOUR_ELEVENLABS_API_KEY>' | sudo systemd-creds encrypt \
     --name=elevenlabs_api_key - /etc/credstore.encrypted/persiancraft-elevenlabs.cred
   openssl rand -hex 32 | tr -d '\n' | sudo systemd-creds encrypt \
     --name=session_secret - /etc/credstore.encrypted/persiancraft-session.cred
   ```
2. **Install Dual-Unit Zero-Trust `systemd` Services:** Copy [deploy/persiancraft-api.service](deploy/persiancraft-api.service) (`InaccessiblePaths` blocks `.env` and Chrome/FFmpeg; shipped 4 GiB default `PERSIANCRAFT_RUNTIME_PROFILE=4gb_safe`, `MemoryHigh=700M`, `MemoryMax=950M`) and [deploy/persiancraft-render@.service](deploy/persiancraft-render@.service) (`PrivateNetwork=yes`, static `persiancraft-render` user + shared `persiancraft-ipc` group, shipped 4 GiB default `PERSIANCRAFT_RUNTIME_PROFILE=4gb_safe`, `MemoryHigh=1.9G`, `MemoryMax=2.3G`, combined `3.25G`) to `/etc/systemd/system/`, verify directory permissions (`data/` `0700`, `assets/` `0750`, `queue/` `2770`, `backups/` `0700`), then run:
   ```bash
   sudo systemctl daemon-reload
   sudo systemctl enable --now persiancraft-api.service
   ```
   > **6 GiB VPS Drop-In Override (`6gb_studio`):** Shipped units default safely to `4gb_safe` (`API: 700M/950M`, `Render: 1.9G/2.3G`). On a 6+ GiB host, install systemd override drop-ins (`sudo systemctl edit persiancraft-api.service` with `PERSIANCRAFT_RUNTIME_PROFILE=6gb_studio`, `MemoryHigh=1.2G`, `MemoryMax=1.6G`; and `sudo systemctl edit persiancraft-render@.service` with `PERSIANCRAFT_RUNTIME_PROFILE=6gb_studio`, `MemoryHigh=2.6G`, `MemoryMax=3.2G`), then reload and restart.
3. **Configure Caddy HTTPS:** Import [deploy/Caddyfile.snippet](deploy/Caddyfile.snippet) with your domain (TLS 1.3, `50MB` max upload, strict CSP/HSTS/`nosniff`, forwarding `X-Real-IP` to `127.0.0.1:8765`; `/metrics` stays blocked to non-loopback callers).
4. **Verify Readiness & Smoke Test (0 Credits):**
   ```bash
   curl -fsS http://127.0.0.1:8765/api/v1/health/ready | python3 -m json.tool
   curl -fsS http://127.0.0.1:8765/api/v1/system/resources | python3 -m json.tool
   ```

*(All 38 environment variables, security controls & troubleshooting: [docs/SECURITY_QA_AND_OPERATIONS.md](docs/SECURITY_QA_AND_OPERATIONS.md).)*

---

## Quality, Security & Supply-Chain Verification Suite

```bash
# 1. Lockfile, lint, typecheck, dead-code, workflow audit & TIERS parity
uv lock --check --python 3.12
uvx ruff==0.17.7 check .
uvx ty==1.4.0 check persiancraft --python .venv/bin/python
uvx vulture==2.16 persiancraft scripts tests --min-confidence 100 --sort-by-size
uvx zizmor==1.33.1 .github/workflows/
cmp -s TIERS.md persiancraft/agent_docs/tiers.md

# 2. Full TDD + Hypothesis brand-pack/stateful fuzzing + Schemathesis v4 OpenAPI fuzzing + branch coverage
.venv/bin/pytest -m "not slow" -q --cov=persiancraft --cov-branch --cov-fail-under=80

# 3. Deterministic 22-case Persian & compliance golden evals (pass^3 = 1.00)
.venv/bin/python -m evals.harness --trials 3

# 4. Dependency CVE scan & CycloneDX 1.5 SBOM export
osv-scanner scan --lockfile=uv.lock
uv export --locked --all-extras --format cyclonedx1.5 --preview-features sbom-export -o sbom.cdx.json
```
