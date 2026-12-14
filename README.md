# PersianCraft Studio

[![Release](https://img.shields.io/badge/release-v2.2.0-2563EB)](https://github.com/FReak4L/PersianCraft/releases/tag/persiancraft-studio-v2.2.0)
[![CI](https://github.com/FReak4L/PersianCraft/actions/workflows/ci.yml/badge.svg)](https://github.com/FReak4L/PersianCraft/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-%3E%3D3.12-3776AB)](pyproject.toml)
[![Core Deps](https://img.shields.io/badge/runtime%20deps-7%20Python%20%7C%200%20npm-16A34A)](pyproject.toml)
[![Claude Code & MCP](https://img.shields.io/badge/Claude%20Code-CLAUDE.md%20%7C%2011--Tool%20MCP-7C3AED)](docs/CLAUDE_ECOSYSTEM.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-64748B)](LICENSE)

**PersianCraft Studio (`v2.2.0`)** is a standalone, modular, Persian-first video studio engine for `9:16`, `16:9`, `1:1`, and `4:5` video production. It runs on a hardened **4 to 6 GiB CPU-only VPS** with an idle footprint under `70 MiB`, **7 core runtime Python dependencies**, **0 npm runtime dependencies**, and **$0.00 offline test execution**.

One voice synthesis populates Block-Level Audio CAS and renders all four aspect ratios at zero extra TTS cost. Before spending any cloud credit, the engine runs a 17+23-rule linter, generates a zero-credit `3x2` hero contact sheet for visual approval, enforces a 2-phase SQLite WAL credit reservation, and verifies every finished MP4 against a SHA-256 tamper-evident Gate 4 QA receipt.

---

## Quick Navigation

[Quickstart](#quickstart-60-seconds) | [Choose Your Path](#choose-your-path) | [Architecture](#architecture-overview) | [Complete Feature Matrix](#complete-feature-matrix) | [Claude Code & MCP](#claude-code--11-tool-persiancraft-mcp) | [CLI & REST API](#cli--rest-api) | [Plugins & HookBus](#modular-9-contract-plugin-system--hookbus) | [Hardware & Production Deployment](#hardware-profiles--production-deployment) | [Verification Suite](#quality-security--verification-suite) | [Documentation Map](#documentation-map)

## Choose Your Path

| Who you are | Start here | Primary interface |
| :--- | :--- | :--- |
| **Creator / Editor** | [Quickstart](#quickstart-60-seconds) + [VIDEO.md Grammar](persiancraft/agent_docs/video_md.md) | RTL Web Studio (`http://127.0.0.1:8765/`) & `VIDEO.md` |
| **Claude Code / AI Agent** | [CLAUDE.md](CLAUDE.md) + [AGENTS.md](AGENTS.md) + [Claude Ecosystem Guide](docs/CLAUDE_ECOSYSTEM.md) | 11-tool `persiancraft-mcp` + 3 MCP resources + Architect Skill |
| **Python / Renderer Developer** | [Architecture](docs/ARCHITECTURE.md) + [Capabilities Catalog](docs/CAPABILITIES_CATALOG.md) + [CLI & API Reference](docs/CLI_AND_API_REFERENCE.md) | `persiancraft` CLI, 43 FastAPI routes, 9 plugin protocols |
| **Production VPS Operator** | [Hardware & Production Deployment](#hardware-profiles--production-deployment) + [Security, QA & Ops](docs/SECURITY_QA_AND_OPERATIONS.md) | Dual-unit `systemd`, `systemd-creds`, Caddy TLS 1.3 |

---

## Quickstart (60 Seconds)

**Prerequisites:** Python `>= 3.12`, [`uv`](https://docs.astral.sh/uv/), Node `22` (renderer syntax & CDP checks), and `ffmpeg` / `ffprobe` on `PATH`.

```bash
git clone https://github.com/FReak4L/PersianCraft.git
cd PersianCraft

# 1. Install locked runtime + dev packages (optional extras: --extra mcp, --extra cutaway, --extra nlp-onnx)
uv sync --locked --extra dev

# 2. Create an untracked local .env from template (never commit .env)
cp .env.example .env
python3 -c "import secrets; print(secrets.token_hex(32))"

# 3. Initialize SQLite WAL database and verify local health (0 cloud credits)
.venv/bin/persiancraft init-db
.venv/bin/persiancraft health

# 4. Run offline tests with branch coverage + 22 deterministic Persian golden evals
.venv/bin/pytest -m "not slow" -q --cov=persiancraft --cov-branch --cov-fail-under=80
.venv/bin/python -m evals.harness --trials 3
```

Start the API server and RTL Web Studio on loopback:

```bash
.venv/bin/uvicorn persiancraft.api.app:create_app --factory --host 127.0.0.1 --port 8765 --workers 1
```

Render a zero-credit `3x2` contact sheet, verify a QA receipt, or inspect metrics:

```bash
.venv/bin/persiancraft render --project demo_project --aspect 9:16 --contact-sheet 3x2
.venv/bin/persiancraft verify-receipt data/renders/demo_project/qa_receipt.json
curl -fsS http://127.0.0.1:8765/metrics | head -n 20
```

### Example: Dual-Track Persian `VIDEO.md`

`MarkdownVideoDirector` round-trips plain Markdown directly to and from canonical `ProjectSpecV1` without PyYAML. Visual captions stay concise in `display`, while spoken verbalizations and up to two ElevenLabs audio tags live in `tts`:

```markdown
---
id: jet_turbine_short
title: موتور جت چگونه کار می‌کند؟
capsule: cutaway_explainer
aspect_ratio: 9:16
tone_id: fast_viral_explainer
---

## Beat b1 [hook]
- scene_type: kinetic_typo
- duration_ms: 2600
- display: موتور جت در ۵ ثانیه!
- tts: [excited] موتور جت در پنج ثانیه!

## Beat b2
- scene_type: blueprint_puppet
- duration_ms: 3600
- display: هوا تا فشار ۴۰ بار فشرده می‌شه
- tts: هوا تا فشارِ چهل بار فشرده می‌شه.
```

---

## Architecture Overview

```mermaid
flowchart TD
  IN["VIDEO.md / 6 Genre Capsules / Web Studio / 11-Tool MCP / 43-Route API"] --> DIR["Director (MarkdownVideoDirector / Interactive / Manual) -> ProjectSpecV1"]
  DIR --> NLP["Persian NLP & 5 Tones (Kurdish/Urdu + ZWNJ + Optional ONNX Ezafe)"]
  NLP --> LINT["17+23-Rule ProjectLinter (RTL, Safe Zones, TASL, Disclosure, Budgets)"]
  LINT --> HERO["BEFORE_TTS_SPEND 1-Hero-Shot Gate: 3x2 Contact Sheet (0 Credits)"]
  HERO -->|"HTTP 412 until SQLite BEGIN IMMEDIATE digest approval"| TTS["Voice & Audio CAS: ElevenLabs v4/v4_turbo + Piper/TinyAva/Mic (1 Synthesis = 4 Aspects)"]
  TTS --> VGEN["5-Provider Cost/s VideoGen Router (Wavespeed/Fal/Higgsfield/RunPod/Blender) + Video CAS"]
  VGEN --> STAGE["3 Render Engines: Zero-Chrome video_plate+ASS | Chrome CDP (10 ESM Scenes) | Opt-in Skia pictex_pill"]
  STAGE --> FFM["Rec. 709 libx264 (0.5s Closed GOP, Hybrid A/B) + 2-Pass -14 LUFS Stereo + FTS5 SfxVault"]
  FFM --> QA["Gate 4 Media QA -> SHA-256 Tamper-Evident qa_receipt.json (video_ready: true)"]
  QA --> EXP["MultiPlatformExportProvider (YT Shorts/16:9, Reels, TikTok, Aparat, Telegram, C2PA >= 2.1)"]
  BLENDER["Offline GPU Workstation: EL4CTEO/rust-blender-mcp (Apache-2.0)"] -.->|"Pre-rendered PNG/WebP/MP4 -> CAS (Zero Render-Time RPC)"| STAGE
```

**Core lifecycle:** Every job moves through a 14-state `JobStage` state machine (`DRAFT` -> `PREVIEW_LOCAL` -> `SCRIPT_LOCKED` -> `BUDGET_RESERVED` -> `CALLING_CLOUD` -> `CAS_HIT` / `CAS_COMMITTED` -> `ALIGNED` -> `MEDIA_READY` -> `RENDERED` -> `MASTERED` -> `QA_PASS` -> `EXPORTED`, or `FAILED`). Full details live in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/c4/c4-architecture.md](docs/c4/c4-architecture.md).

---

## Complete Feature Matrix

### 1. Multi-Aspect Rendering & Safe-Zone Profiles

One voice synthesis serves all four formats via Block-Level Audio CAS (Block 0 hook isolated from body blocks):

| Aspect Ratio | Canvas (`W x H`) | Safe-Zone Profiles (`config/safe_zones.json`) | Primary Destinations |
| :--- | :--- | :--- | :--- |
| **`9:16`** | `1080x1920` | `universal`, `youtube_shorts`, `instagram_reels`, `tiktok`, `triple_safe` | YouTube Shorts, Instagram Reels, TikTok |
| **`16:9`** | `1920x1080` | `youtube_16x9`, `aparat_16x9` | YouTube Long-Form, Aparat |
| **`1:1`** | `1080x1080` | `square_1x1` | Telegram Channel, Square Feed |
| **`4:5`** | `1080x1350` | `instagram_feed_4x5` | Instagram Feed, Product Showcases |

### 2. 10 Pure-ESM Scene Plugins (`renderer/scenes/`, 0 npm deps)

Every scene renders deterministically through `__PERSIANCRAFT_SEEK__` using pure-ESM motion helpers (`spring.mjs`, `eye_fsm.mjs`, `ik2bone.mjs`) and Persian cursive-safe RTL animation (word, grapheme, transform, opacity, and stroke only; never per-character opacity splits):

| Scene Plugin | Best For | Visual Mechanism |
| :--- | :--- | :--- |
| `blueprint_puppet` | Technical explainers | Schematic blueprint grid + optional 2D lip-synced narrator rig |
| `kinetic_typo` | Viral hooks, quotes, manifestos | High-impact RTL display typography + active-word highlight |
| `photo_kenburns` | Documentary & editorial B-roll | Allowlisted still plate with deterministic pan/zoom |
| `split_compare` | Before/after, product vs. rival | Responsive split-panel comparison with animated divider |
| `data_kpi_chart` | Finance, crypto, macro briefings | Animated KPI counters, bars, and sparklines |
| `whiteboard_stroke` | Educational walkthroughs | Procedural SVG `stroke-dashoffset` line art |
| `depth_cutout` | Text-behind-speaker reels | 3-layer parallax (`z` cutout above giant Persian RTL headline) |
| `code_walkthrough` | Developer tutorials & AI demos | Syntax-focused code card with line spotlight & terminal callout |
| `comic_drama` | Illustrated storytelling | Multi-panel framed ink artwork with dramatic speech beats |
| `product_showcase` | E-commerce & launch reels | Hero product plate, spec badges, and Persian pricing card |

### 3. 9 W3C DTCG `ThemePackV2` Style Packs & 6 Genre Capsules

`persiancraft/core/themes.py` validates W3C DTCG v2.0 packs and upgrades v1.0 packs into sanitized `--sc-*` CSS custom properties with CSS-injection guards.

- **9 Style Packs (`config/style_packs/*.json`):** `blueprint_puppet`, `cutaway`, `cutaway_studio`, `editorial_noir_gold`, `fintech_terminal`, `manhwa_ink_comic`, `retro_desk`, `swiss_minimal_paper`, `terminal_obsidian`.
- **6 Genre Capsules (`config/genre_capsules/*.json`):** all six enable `require_hero_approval=True` by default.

| Capsule ID | Default Style Pack | Default Aspect | Target Format |
| :--- | :--- | :--- | :--- |
| `persian_explainer` | `blueprint_puppet` | `9:16` | Persian whiteboard & technical Shorts explainers |
| `cutaway_explainer` | `cutaway_studio` | `9:16` | Mechanical & engineering 3D cutaway explainers |
| `finance_data` | `fintech_terminal` | `16:9` | Macro, crypto, and quantitative data briefings |
| `editorial_news` | `editorial_noir_gold` | `9:16` | High-contrast editorial news dispatches & essays |
| `comic_story` | `manhwa_ink_comic` | `9:16` | Illustrated comic-drama storytelling |
| `product_showcase` | `swiss_minimal_paper` | `4:5` | Clean product comparison & launch showcases |

### 4. Persian Linguistics, Voice, Aligners & Broadcast Audio

- **Orthography & BiDi (`persiancraft/core/persian.py`):** Normalizes Arabic Yeh/Kaf (`ي`/`ك`) and 4 Kurdish/Urdu look-alikes (`ە`/`ھ`/`ہ`/`ې`), inserts closed-class ZWNJ (`می‌`, `نمی‌`, `‌ها`), protects explicit diacritics (kasra, damma, shadda, tanwin), caps Zalgo runs, binds Persian orphan words, isolates mixed LTR/SI spans (`FSI`/`PDI` & `<bdi>`), and blocks UTS #55 `U+2028`/`U+2029` line-break spoofing.
- **NLP Adapters & Tone Presets (`persian_nlp/adapters.py`, `persian_tones.py`):** `ShekarNormalizerAdapter`, `ParsiNormTtsVerbalizer` (currency, Jalali dates, numbers strictly in `tts_text`), `PersianG2pTinyAdapter` (HomoRich homograph check + `predict_ezafe_candidates()` with optional ONNX Ezafe via `--extra nlp-onnx`), `build_token_crosswalk()` (1-to-N non-duplicated alignment), `compute_persian_wer()`, and **5 tone presets** (`conversational_tehrani`, `fast_viral_explainer`, `suspense_dramatic`, `sarcastic_genz`, `newsreader_doc`).
- **5 Voice Providers (`providers/voice/`):** `elevenlabs_rest` (`eleven_v4_turbo`/`eleven_v4` hybrid routing, PCM 24 kHz + timestamps, SFX v3, pronunciation dictionary sync, legacy Dec-31 voice sunset guard), opt-in `gemini_2_5_flash_tts`, offline `human_deepfilter` (`DeepFilterNet3`), opt-in offline `piper_farsi` (`PiperFarsiProvider`, ONNX), and offline `tiny_ava_v2` (`TinyAvaPreviewProvider`).
- **3 Aligners, SFX Vault & Mastering (`providers/aligner/`, `providers/audio/`):** `elevenlabs_native_ts`, `faster_whisper_stable_ts` (MIT INT8 CTranslate2), isolated `mms_q8_onnx` subprocess worker, `SileroVadSegmenter` + pre-alignment `silenceremove` / `trim_silence_edges_binary_search`, `workers/demucs_sep.py`, SQLite FTS5 CC0 `SfxVault` + equal-power stereo `sfx_bus`, and `FfmpegTwoPassAudioMaster` (2-pass `-14.0 LUFS`, `TP=-1.5 dBTP`, `-ac 2`, `48 kHz`, BGM/ad sidechain ducking, `librubberband` formant-preserving `post_atempo` synced to ITU-R BT.1359 `+/-15 ms`).

### 5. Three Render Engines, Captions, VideoGen Router & Visual Media

- **Zero-Chrome `video_plate` + RTL ASS (`cdp_ffmpeg.py`, `ass_captions.py`):** Single-pass Rec. 709 libx264 rendering with `libass` complex shaping, proper RTL BiDi word order, `CalloutRTL` beat callouts, configurable `BackPlate`, `bold_outline` + bottom scrim, and assetless disclosure/sponsor/badge pill overlays without launching Chromium.
- **Chrome CDP Stage (`cdp_transparent`) & Hybrid Assembly (`ffmpeg_spec.py`, `plate_mux.py`):** Headless Chromium over `pipe:0` with automatic layer ownership filtering (`composition_graph.layers`, `graph.layers`, `layers`, `overlay_descriptors`) to prevent double watermarks, plus closed-GOP `0.5s` stream-copy hook splicing (`build_hybrid_concat_copy_cmd`), crossfades (`build_hybrid_xfade_cmd`), and direct-seek contact sheets.
- **Opt-In Skia Pill Captions (`pictex_pill.py`, `caption_renderer="pictex_pill"`):** Path A uses the already-locked optional `cutaway` extra (`skia-python>=144.1`, strictly lazy import), rendering deduplicated tight-cropped pill RGBA PNGs clamped inside `safe_area` over a single deadline-bounded `image2pipe` stdin writer thread while preserving non-caption ASS disclosures/callouts.
- **5-Provider Cost-per-Second VideoGen Router & Character Continuity (`providers/video_gen/`):** Routes beats to the cheapest qualifying provider with `$0.003` FLUX Schnell keyframe + I2V arbitrage, byte-hashed `CharacterSheetSpec` (`@character`) Video CAS, `VideoGenBulkheads`, `SlidingWindowRateLimiter`, and fail-closed budget isolation (`PERSIANCRAFT_VIDEO_BUDGET_ENABLED=False` default).
- **Offline Icons, Still Matting, Brand Packs, Taste Profiler & 3D Lane:**
  - `VectorMotionProvider`: offline `@iconify/json` resolution (aliases + flip/rotate) + `defusedxml` sanitization + `resvg` PNG rasterization (`0` Chrome).
  - `CommercialMattingProvider` + `workers/onnx_matting.py`: still-only ONNX matting (`<= 4096x4096`, `<= 25 MiB`, `enable_cpu_mem_arena=False`, `modnet` Apache-2.0 on `4gb_safe`, `birefnet-general-lite` MIT on `6gb_studio`, non-commercial `bria-rmbg-2.0` blocked).
  - `core/brand_pack.py`: Zero-Trust portable Brand Pack `.zip` import/export under 7 archive security guards (CWE-22, CWE-59, encrypted entries, 64-file cap, 10 MiB/32 MiB caps, 50x zip-bomb guard, `defusedxml` SVG check).
  - `tools/taste_profiler.py`: reference media CIELAB palette (`compute_palette_median_mad`), temporal motion mask, and cut-rhythm extractor (`extract_style_pack`).
  - Offline GPU 3D Workstation: zero Blender/Rust on VPS via Apache-2.0 `EL4CTEO/rust-blender-mcp` -> CAS / `UserUploadMediaProvider` ingestion ([docs/OFFLINE_3D_BLENDER_WORKFLOW.md](docs/OFFLINE_3D_BLENDER_WORKFLOW.md)).

<details>
<summary><strong>VideoGen 5-Provider Pricing & Routing Table (click to expand)</strong></summary>

| Provider ID | Billing | Default Model | Reference Pricing | Modes | Rate Limit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `blender_local` | `free_local` | `blender_4_5_cutaway` | `$0.00/s` | `t2v`, `i2v`, `v2v` | `120/60s` |
| `wavespeed` | `paid_cloud` | `wavespeed-ai/wan-2.2/i2v-720p-ultra-fast` | `$0.02/s` (`wan-2.2`), `$0.025/s` (`wan-2.6-flash`), `$0.003` FLUX keyframe | `t2v`, `i2v` | `30/60s` |
| `fal` | `paid_cloud` | `fal-ai/kling-video/v2.5-turbo/standard/image-to-video` | `$0.042/s` (`kling v2.5`), `$0.07/s` (`kling v2.6 pro`), `$0.003` FLUX keyframe | `t2v`, `i2v`, `flf2v` | `30/60s` |
| `higgsfield` | `paid_cloud` | `higgsfield-dop-standard` | `$0.125` flat (`5s`) | `t2v`, `i2v`, `v2v` | `20/60s` |
| `runpod_comfy` | `paid_cloud` | `comfyui-wan22-l40s` | `$0.000525/gpu-s` (warm/batch gated) | `t2v`, `i2v`, `v2v`, `flf2v`, `extend` | `20/60s` |

</details>

### 6. Opt-In Tier-2 Option #5 Micro-Upgrades (`0 MiB` RAM / `0 ms` CPU When Off)

| Module | Location | Behavior When Enabled |
| :--- | :--- | :--- |
| **Talking-Head Pre-Tightener** | `media/adapters.py:pre_tighten_talking_head_video` | External `auto-editor` CLI wrapper for raw talking-head clips (`0` PyPI deps, atomic replace, fallback to original) |
| **Pre-TTS Batched Proofreader** | `director/adapters.py:proofread_draft_beats_batched` | `DRAFT`-only async LLM proofreader with omission-preserving `BeatSpec.model_validate` & UTS #55 guard |
| **CC0 Archival Stills** | `media/adapters.py:ArchivalCc0MediaSource` | Openverse & Wikimedia Commons CC0/PDM search/download via `ssrf_safe_fetch` (`follow_redirects=False`), isolated 2-worker DNS pool + `TaslAttribution` |
| **ThorVG Lottie Sidecar** | `media/adapters.py:ThorVgLottieSidecar` | Zero-Chrome Lottie JSON validator (`<= 5 MiB`) + `tvg-lottie2gif`/`thorvg` CLI + FFmpeg overlay (`eof_action=pass`) |
| **Shot-Pacing Audit** | `pipeline/media_qa.py:measure_scene_pacing` | Enabled via `MediaExpectations(check_scene_pacing=True)`; measures longest shot & cuts/min via lazy `scenedetect`, skipping cleanly if uninstalled |

### 7. Approval Gate, Multi-Platform Export, Gate 4 QA & Web Studio

- **1-Hero-Shot Approval Gate:** Enabled via `PipelineRunOptions(require_hero_approval=True)`, `spec.extensions["require_hero_approval"] = True` (default on all 6 Genre Capsules), or a `HookEvent.BEFORE_TTS_SPEND` subscriber. Blocks cloud synthesis with HTTP `412` (`hero_approval_required`, `0` credits spent) until a `3x2` contact sheet is bound to the project revision digest via atomic SQLite `BEGIN IMMEDIATE`. Projects that disable `require_hero_approval` proceed directly.
- **Multi-Platform Export & Compliance:** `MultiPlatformExportProvider` emits publish sheets and C2PA >= 2.1 / EU AI Act Art. 50 (2026-08-02) disclosure checklists for `youtube_shorts`, `instagram_reels`, `tiktok`, `aparat`, and `telegram_channel` (1024-char ZWNJ-safe caption), and `export_nle_and_platforms` returns those publish sheets with a structured timeline summary (`fps`, `width`, `height`, `beat_count`, `layer_count`).
- **Gate 4 Media QA (`pipeline/media_qa.py`):** Verifies resolution, FPS, H.264/yuv420p/BT.709 tags, black/freeze ratios, `-14 LUFS` / `TP <= -1.5`, `caption_eof_overrun`, and ASS/HUD safe-zone overlap, writing a SHA-256 tamper-evident `qa_receipt.json` required for `video_ready: true`.
- **RTL Web Studio (`persiancraft/web/index.html`):** Visual style-pack picker, 4-aspect safe-zone simulator, dual-pane script/storyboard editor, Persian caption presets, Brand Kit drawer, and frame preview scrubbing.

---

## Claude Code & 11-Tool `persiancraft-mcp`

Core installation stays at **7 runtime dependencies** (`fastapi`, `uvicorn`, `pydantic`, `pydantic-settings`, `httpx`, `argon2-cffi`, `defusedxml`). Install the optional `mcp` extra (`fastmcp>=4.2.9,<5.0.0`, 0 OSV advisories) when connecting Claude Code, Claude Desktop, or agent harnesses:

```bash
uv sync --locked --extra mcp
# or pip:
pip install 'persiancraft-studio[mcp]'
```

### Connect to Claude Code or Claude Desktop

```bash
# Register stdio transport directly in Claude Code
claude mcp add persiancraft -- "$(pwd)/.venv/bin/persiancraft-mcp"

# Or run standalone stdio transport
.venv/bin/persiancraft-mcp

# Or run hardened loopback Streamable HTTP (refuses non-loopback --host; enforces Bearer token + Host + Origin guards)
export PERSIANCRAFT_MCP_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"
.venv/bin/persiancraft-mcp --transport streamable-http --host 127.0.0.1 --port 8765
```

### Exposed MCP Tools (`persiancraft.mcp_server.TOOL_NAMES`)

| # | Tool Name | Spend | Purpose |
| :--- | :--- | :--- | :--- |
| 1 | `project_create_or_update` | `0` | Create or update a `ProjectSpecV1` from `VIDEO.md` or canonical JSON |
| 2 | `rework_beat` | `0` | Surgically patch one beat while preserving untouched Audio CAS block keys |
| 3 | `project_lint` | `0` | Run the 17+23-rule deterministic `ProjectLinter` (RTL, TASL, safe zones) |
| 4 | `estimate_credits` | `0` | Dry-run credit estimate + live Credit Governor ledger summary |
| 5 | `preview_frame` | `0` | Render or queue zero-credit still frames at millisecond timestamps |
| 6 | `preview_contact_sheet` | `0` | Render or queue a zero-credit `cols x rows` hero contact sheet (`3x2`) |
| 7 | `approve_and_render` | Gated | Atomically record hero approval and run the full modular render pipeline |
| 8 | `render_multi_aspect` | `0` extra (2–4) | Render multiple aspect ratios sequentially reusing Audio CAS |
| 9 | `export_nle_and_platforms` | `0` | Export YouTube/Reels/TikTok/Aparat/Telegram publish sheets, disclosure checklists, and timeline summary |
| 10 | `catalog_list` | `0` | Inspect valid themes, genre capsules, plugins, tones, scenes, and schema |
| 11 | `studio_health` | `0` | Report plugin health, credit ledger, resources, profile, and Gate 4 receipt verification |

**Built-in agent surfaces:** [`CLAUDE.md`](CLAUDE.md), [`AGENTS.md`](AGENTS.md), [`TIERS.md`](TIERS.md), [`.claude/skills/persiancraft-architect/SKILL.md`](.claude/skills/persiancraft-architect/SKILL.md), and three live MCP resources (`persiancraft://docs/agent-workflow`, `persiancraft://docs/video-md`, `persiancraft://docs/tiers`). Safe defaults hold across every tool (`approve_hero=false`, `expected_max_credits=0`, every error returns `error.details.hint`, and `video_ready: true` requires a passing Gate 4 QA receipt). See [docs/CLAUDE_ECOSYSTEM.md](docs/CLAUDE_ECOSYSTEM.md).

---

## CLI & REST API

- **9 CLI subcommands (`persiancraft`, lazy cold-start):** `init-db`, `health`, `plugins`, `estimate`, `smoke-test-elevenlabs`, `render`, `preview-worker`, `verify-receipt`, `materialize-plates`. Deterministic `render` exit codes: `0` (pass), `2` (linter error), `3` (approval/credit cap), `4` (QA or render failure).
- **43 FastAPI routes across 9 routers (`persiancraft/api/routers/`):** `health` (`/api/v1/health`, `/ready`, `/system/resources`, `/kill-switch`, `/backup`), `auth` (Argon2id login/logout/session + revocation store), `projects` (CRUD, compose, lint, preflight, export-plan, persian-preview, asset upload), `jobs` (run, steps, events), `plugins` (list, health, catalog, hot-configure), `brand_kits`, `campaigns` (ad campaigns + overlay presets), `audio` (pronunciation dict + credit summary), and `video_providers` (catalog, probe, quote, quote-manifest, reconcile-unknown), plus `/` (Web Studio), `/metrics` (Prometheus), and `/openapi.json`.

See [docs/CLI_AND_API_REFERENCE.md](docs/CLI_AND_API_REFERENCE.md) for every CLI flag and all 43 route schemas.

---

## Modular 9-Contract Plugin System & HookBus

`PluginRegistry` (`persiancraft/core/plugins.py`) manages **9 `@runtime_checkable` `Protocol` contracts** (`27` built-in plugins in `providers/builtin.py`) with priority ranking, `resolve_chain` fallback, and `config/plugins.json` overrides. `HookBus` (`persiancraft/core/hooks.py`) dispatches **8 async lifecycle events** (`before_script_lock`, `before_tts_spend`, `after_audio_commit`, `before_compose_layers`, `after_compose_layers`, `before_render`, `after_render`, `before_export`).

<details>
<summary><strong>All 9 Plugin Contracts & 27 Built-In Plugins (click to expand)</strong></summary>

| # | `PluginKind` | Protocol | Built-in Plugin IDs |
| :--- | :--- | :--- | :--- |
| 1 | `director` | `DirectorProvider` | `interactive_handoff`, `manual_editor`, `markdown_video_director` |
| 2 | `voice` | `VoiceProvider` | `elevenlabs_rest`, `gemini_2_5_flash_tts`, `human_deepfilter`, `piper_farsi`, `tiny_ava_v2` |
| 3 | `aligner` | `AlignerProvider` | `elevenlabs_native_ts`, `faster_whisper_stable_ts`, `mms_q8_onnx` |
| 4 | `media` | `MediaProvider` | `hero_art`, `real_photo_tasl`, `commercial_matting`, `vector_motion`, `user_upload`, `blender_local`, `wavespeed`, `fal`, `higgsfield`, `runpod_comfy` |
| 5 | `overlay` | `OverlayProvider` | `builtin_overlay`, `sponsor_ad_overlay` |
| 6 | `audio_master` | `AudioMasterProvider` | `ffmpeg_two_pass_master` |
| 7 | `render` | `RenderBackend` | `chrome158_cdp_ffmpeg` |
| 8 | `qa_critic` | `QACriticProvider` | `deterministic_qa_critic` |
| 9 | `export` | `ExportPublishProvider` | `multi_platform_export` |

</details>

<details>
<summary><strong>Example: Registering a Custom Overlay Plugin & HookBus Subscriber</strong></summary>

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
        priority=40,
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

</details>

---

## Hardware Profiles & Production Deployment

Set `PERSIANCRAFT_RUNTIME_PROFILE` in `.env` or systemd (`config/runtime_profiles.json`):

| Setting | `4gb_safe` | `6gb_studio` (Default) | Notes |
| :--- | :--- | :--- | :--- |
| `PERSIANCRAFT_RUNTIME_PROFILE` | `4gb_safe` | `6gb_studio` | Controls x264 threads/lookahead & still matting |
| Dual-unit `systemd` (`api` / `render@`) | `950M` / `2.3G` | `1.6G` / `3.2G` | cgroup v2 hard ceiling (`OOMPolicy=stop`) |
| `x264_threads` / `x264_rc_lookahead` | `2` / `20` | `3` / `30` | Active keys in `config/runtime_profiles.json` |
| Still Matting Default (`commercial_matting`) | `modnet` (Apache-2.0) | `birefnet-general-lite` (MIT) | `enable_cpu_mem_arena=False` |
| `PERSIANCRAFT_MIN_FREE_RAM_MIB` | `400` | `400` | Resource Governor minimum free RAM floor |
| `PERSIANCRAFT_BIREFNET_MIN_FREE_RAM_GIB` | `3.2` | `2.6` | Minimum free RAM to admit `birefnet-general-lite` |

### Hardened Zero-Trust Deployment Steps

1. **Seal secrets with `systemd-creds`** (`$CREDENTIALS_DIRECTORY` overrides env and `.env`):
   ```bash
   sudo install -d -m 0700 /etc/credstore.encrypted
   printf '%s' '<YOUR_ELEVENLABS_API_KEY>' | sudo systemd-creds encrypt \
     --name=elevenlabs_api_key - /etc/credstore.encrypted/persiancraft-elevenlabs.cred
   openssl rand -hex 32 | tr -d '\n' | sudo systemd-creds encrypt \
     --name=session_secret - /etc/credstore.encrypted/persiancraft-session.cred
   ```
2. **Install dual-unit `systemd` services:** Copy [deploy/persiancraft-api.service](deploy/persiancraft-api.service) (blocks `.env`, Chrome, and FFmpeg; shipped `4gb_safe` default `MemoryHigh=700M`, `MemoryMax=950M`) and [deploy/persiancraft-render@.service](deploy/persiancraft-render@.service) (`PrivateNetwork=yes`, static `persiancraft-render` user + `persiancraft-ipc` group, shipped `4gb_safe` default `MemoryHigh=1.9G`, `MemoryMax=2.3G`) to `/etc/systemd/system/`, verify permissions (`data/` `0700`, `assets/` `0750`, `queue/` `2770`, `backups/` `0700`), and enable:
   ```bash
   sudo systemctl daemon-reload
   sudo systemctl enable --now persiancraft-api.service
   ```
   > **6 GiB VPS drop-in (`6gb_studio`):** Shipped units default safely to `4gb_safe` (`API: 700M/950M`, `Render: 1.9G/2.3G`). On a 6+ GiB host, apply drop-ins via `sudo systemctl edit persiancraft-api.service` (`PERSIANCRAFT_RUNTIME_PROFILE=6gb_studio`, `MemoryHigh=1.2G`, `MemoryMax=1.6G`) and `sudo systemctl edit persiancraft-render@.service` (`PERSIANCRAFT_RUNTIME_PROFILE=6gb_studio`, `MemoryHigh=2.6G`, `MemoryMax=3.2G`), then reload and restart.
3. **Configure Caddy HTTPS:** Import [deploy/Caddyfile.snippet](deploy/Caddyfile.snippet) (TLS 1.3, `50MB` upload cap, strict CSP/HSTS/`nosniff`, forwarding `X-Real-IP` to `127.0.0.1:8765`, blocking external `/metrics`).
4. **Verify readiness (0 credits):**
   ```bash
   curl -fsS http://127.0.0.1:8765/api/v1/health/ready | python3 -m json.tool
   curl -fsS http://127.0.0.1:8765/api/v1/system/resources | python3 -m json.tool
   ```

Full environment variable table (all 38 `PERSIANCRAFT_*` settings) and troubleshooting runbook: [docs/SECURITY_QA_AND_OPERATIONS.md](docs/SECURITY_QA_AND_OPERATIONS.md).

---

## Quality, Security & Verification Suite

```bash
# 1. Lockfile, lint, typecheck, dead-code, workflow security & TIERS byte parity
uv lock --check --python 3.12
uvx ruff==0.17.7 check .
uvx ty==1.4.0 check persiancraft --python .venv/bin/python
uvx vulture==2.16 persiancraft scripts tests --min-confidence 100 --sort-by-size
uvx zizmor==1.33.1 .github/workflows/
cmp -s TIERS.md persiancraft/agent_docs/tiers.md

# 2. Offline TDD, Hypothesis brand-pack fuzzing, Schemathesis v4 OpenAPI fuzzing & branch coverage
.venv/bin/pytest -m "not slow" -q --cov=persiancraft --cov-branch --cov-fail-under=80

# 3. 22 deterministic Persian & compliance golden evals (pass^3 = 1.00)
.venv/bin/python -m evals.harness --trials 3

# 4. Dependency CVE scan & CycloneDX 1.5 SBOM export
osv-scanner scan --lockfile=uv.lock
uv export --locked --all-extras --format cyclonedx1.5 --preview-features sbom-export -o sbom.cdx.json
```

---

## Documentation Map

One canonical owner per fact (see [docs/INDEX.md](docs/INDEX.md)):

| Topic | Canonical Document |
| :--- | :--- |
| **Master Index & Governance** | [docs/INDEX.md](docs/INDEX.md) |
| **Claude Code & Agent Policies** | [CLAUDE.md](CLAUDE.md) · [AGENTS.md](AGENTS.md) · [TIERS.md](TIERS.md) · [.claude/skills/persiancraft-architect/SKILL.md](.claude/skills/persiancraft-architect/SKILL.md) |
| **Claude Ecosystem & 11-Tool MCP** | [docs/CLAUDE_ECOSYSTEM.md](docs/CLAUDE_ECOSYSTEM.md) · [persiancraft/agent_docs/agent_workflow.md](persiancraft/agent_docs/agent_workflow.md) · [persiancraft/agent_docs/video_md.md](persiancraft/agent_docs/video_md.md) |
| **System Architecture & C4** | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/c4/c4-architecture.md](docs/c4/c4-architecture.md) · [GLOSSARY.md](GLOSSARY.md) |
| **Full Capabilities Catalog** | [docs/CAPABILITIES_CATALOG.md](docs/CAPABILITIES_CATALOG.md) |
| **CLI (9) & REST API (43) Reference** | [docs/CLI_AND_API_REFERENCE.md](docs/CLI_AND_API_REFERENCE.md) |
| **Security, QA, 38 Env Vars & Ops** | [docs/SECURITY_QA_AND_OPERATIONS.md](docs/SECURITY_QA_AND_OPERATIONS.md) · [SECURITY.md](SECURITY.md) |
| **Offline GPU 3D Blender Guide** | [docs/OFFLINE_3D_BLENDER_WORKFLOW.md](docs/OFFLINE_3D_BLENDER_WORKFLOW.md) |
| **Architecture Decision Records** | [ADR-001](docs/adr/ADR-001-dual-elevenlabs-protocol.md) · [ADR-002](docs/adr/ADR-002-persian-v4-and-v4-turbo.md) · [ADR-003](docs/adr/ADR-003-block-cas-and-hook-ab.md) · [ADR-004](docs/adr/ADR-004-pcm24k-zero-drift-and-aac-editlist.md) · [ADR-005](docs/adr/ADR-005-loadcredential-and-credit-governor.md) · [ADR-006](docs/adr/ADR-006-composable-overlay-and-ad-engine.md) |
| **Deployment & Config Templates** | [.env.example](.env.example) · [deploy/persiancraft-api.service](deploy/persiancraft-api.service) · [deploy/persiancraft-render@.service](deploy/persiancraft-render@.service) · [deploy/Caddyfile.snippet](deploy/Caddyfile.snippet) · [.agents/mcp_config.json.example](.agents/mcp_config.json.example) |
| **Contributing & License** | [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) · [LICENSE](LICENSE) (MIT) |
