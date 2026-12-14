# PersianCraft Studio (`v2.1.0`)

**PersianCraft Studio** is a standalone, modular, Persian-first multi-aspect video studio engine (`9:16`, `16:9`, `1:1`, `4:5`) built to run reliably on a hardened **4–6 GiB CPU-only VPS** (`<70 MiB` idle control plane, **7 core runtime Python dependencies**, **0 npm runtime dependencies**).

`v2.1.0` builds on the `v1.0` Zero-Trust core and `v2.0` studio engine with a single unified Chrome CDP stage, **10 pure-ESM scene plugins**, **9 `ThemePackV2` niches** (W3C DTCG), **6 declarative Genre Capsules**, lossless **`VIDEO.md`** authoring, a **`BEFORE_TTS_SPEND` 1-Hero-Shot Approval Gate**, an optional **10-tool `persiancraft-mcp`** server (`fastmcp>=4.2.9,<5.0.0`), multi-platform **YouTube / Reels / TikTok / Aparat / Telegram** publish-sheet export + structured timeline summaries, isolated still-only CPU ONNX matting, Zero-Trust portable **Brand Pack `.zip`** bundles, a Mobbin-informed Web Studio, and an offline GPU 3D asset lane.

---

## Architecture Overview (`v2.1.0`)

```mermaid
flowchart TD
  IN["VIDEO.md / 6 Genre Capsules / Web Studio / persiancraft-mcp (10 tools)"] --> DIR["PluginKind.DIRECTOR: MarkdownVideoDirector -> ProjectSpecV1"]
  DIR --> LINT["17-Rule ProjectLinter: Format-Aware Caps + RTL Hygiene + TASL"]
  LINT --> HERO["BEFORE_TTS_SPEND 1-Hero-Shot Gate: cdp_pipe.mjs --contact-sheet 3x2 (0 Credits)"]
  HERO -->|"HTTP 412 until SQLite BEGIN IMMEDIATE digest approval"| TTS["ElevenLabs v4 / v4_turbo + Local Fallbacks + Audio CAS (1 Synthesis = 4 Aspects)"]
  TTS --> STAGE["Unified Chrome CDP Stage (0 npm deps): 10 Pure-ESM Scenes + 9 ThemePackV2 + @container"]
  STAGE --> FFM["Diskless image2pipe -> FFmpeg x264 (0.5s Closed GOP) + 2-Pass -14 LUFS MP4"]
  FFM --> EXP["PluginKind.EXPORT: Shorts/16:9 + Reels + TikTok + Aparat + Telegram + Timeline Summary"]
  BLENDER["Offline GPU Workstation: EL4CTEO/rust-blender-mcp (Apache-2.0)"] -.->|"Pre-rendered PNG/WebP/MP4 -> CAS (Zero Render-Time RPC)"| STAGE
```

---

## Core `v2.1.0` Capabilities

### 1. Multi-Aspect Rendering from 1 Voice Synthesis

One ElevenLabs synthesis populates Block-Level Audio CAS, letting you render all **4 aspect ratios** with **0 extra TTS credits** on aspects 2–4:

| Aspect Ratio | Canvas (`W x H`) | Default Safe-Zone Profile | Primary Destinations |
| :--- | :--- | :--- | :--- |
| **`9:16`** | `1080x1920` | `universal` (`youtube_shorts`, `instagram_reels`, `tiktok`, `triple_safe`) | YouTube Shorts, Instagram Reels, TikTok |
| **`16:9`** | `1920x1080` | `youtube_16x9`, `aparat_16x9` | YouTube Long-Form, **Aparat** |
| **`1:1`** | `1080x1080` | `square_1x1` | **Telegram Channel**, Square Feed |
| **`4:5`** | `1080x1350` | `instagram_feed_4x5` | Instagram Feed, Product Showcases |

### 2. 10 Pure-ESM Scene Plugins (`renderer/scenes/`, 0 npm deps)

All scenes run inside the single seekable Chrome CDP stage (`__PERSIANCRAFT_SEEK__`) with pure-ESM spring transitions (`spring.mjs`) and Persian cursive-safe RTL animation (word/grapheme/transform/opacity/stroke only — never per-character opacity splits):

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

### 3. 9 `ThemePackV2` Niches & 6 Declarative Genre Capsules

`persiancraft/core/themes.py` validates W3C DTCG v2.0 packs and automatically upcasts v1.0 packs into strict `--sc-*` CSS custom properties with CSS-injection guards.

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

### 4. Zero-Waste Approval Gate, Export, Matting, Brand Packs & Web Studio

| Subsystem | Verified `v2.1.0` Implementation |
| :--- | :--- |
| **1-Hero-Shot Approval Gate** | When enabled via `PipelineRunOptions(require_hero_approval=True)`, `spec.extensions["require_hero_approval"] = True` (default on all 6 Genre Capsules), or a `HookEvent.BEFORE_TTS_SPEND` subscriber, the gate blocks live cloud synthesis with HTTP `412` (`hero_approval_required`, `0` credits spent) until a `3x2` contact sheet is approved and bound to the project revision digest via atomic SQLite `BEGIN IMMEDIATE`. Projects that leave `require_hero_approval` disabled proceed directly to synthesis without HTTP `412`. |
| **Multi-Platform & Iranian Export** | `MultiPlatformExportProvider` emits publish sheets and disclosure checklists for YouTube Shorts (`youtube_shorts`), Instagram Reels (`instagram_reels`), TikTok (`tiktok`), **Aparat** (`aparat`), and **Telegram Channel** (`telegram_channel`, 1024-char ZWNJ-safe caption), and `export_nle_and_platforms` returns those platform publish sheets alongside a structured timeline summary (`fps`, `width`, `height`, `beat_count`, `layer_count`). |
| **Isolated Still-Only ONNX Matting** | `persiancraft/workers/onnx_matting.py` + `CommercialMattingProvider` run commercial-safe **`modnet`** (Apache-2.0, `4gb_safe`) and **`birefnet-general-lite`** (MIT, `6gb_studio`) strictly on still/keyframe images (`<= 4096x4096`, `<= 25 MiB`) with `enable_cpu_mem_arena=False`, CWE-367 `dir_fd` path hardening, CAS caching by `(image_sha256, model_id)`, and explicit block on non-commercial `bria-rmbg-2.0`. |
| **Zero-Trust Brand Pack `.zip`** | `persiancraft/core/brand_pack.py` imports/exports portable theme + brand + asset `.zip` bundles under **7 archive guards** (CWE-22 path traversal, CWE-59 symlink/special-file rejection, encrypted-entry block, file-count cap `64`, per-member `10 MiB` & total `32 MiB` caps, `50x` decompression-ratio zip-bomb guard, and `defusedxml` SVG sanitization) verified by Hypothesis fuzzing. |
| **Mobbin-Informed Web Studio** | RTL Admin Web Studio (`persiancraft/web/index.html`) with visual theme-pack picker, multi-aspect switcher & live safe-zone simulator, dual-pane script/storyboard view, Persian caption presets, Brand Kit drawer, and frame preview scrubbing. |
| **Persian Linguistics & Voice** | Dual-track beats (`display_text` + `tts_text`), 5 calibrated Persian tone presets (`conversational_tehrani`, `fast_viral_explainer`, `suspense_dramatic`, `sarcastic_genz`, `newsreader_doc`), W3C ALREQ RTL CSS (`Vazirmatn` `ss01`), ElevenLabs (`eleven_v4_turbo`/`eleven_v4`, `music_v2_5`, `scribe_v3`, `dubbing_v2`) + commercial-safe local fallbacks (`tiny_ava_v2`, `DeepFilterNet3`, `SileroVadSegmenter`, `FasterWhisperStableTsAligner`, 2-pass `-14 LUFS` `loudnorm`). |
| **Offline 3D Asset Lane** | Zero Blender/Rust on VPS. Render plates offline on a GPU workstation with Apache-2.0 `EL4CTEO/rust-blender-mcp` -> verified `CAS` / `UserUploadMediaProvider` ingestion. See [docs/OFFLINE_3D_BLENDER_WORKFLOW.md](docs/OFFLINE_3D_BLENDER_WORKFLOW.md). |

---

## Optional 10-Tool `persiancraft-mcp` Server

The core installation stays lean at **7 runtime dependencies** (`fastapi`, `uvicorn`, `pydantic`, `pydantic-settings`, `httpx`, `argon2-cffi`, `defusedxml`). Install the optional MCP extra (`fastmcp>=4.2.9,<5.0.0`, 0 OSV advisories) only when connecting coding/director agents:

```bash
pip install 'persiancraft-studio[mcp]'
# or with uv:
uv sync --locked --extra mcp
```

Run over `stdio` (default) or loopback-only `streamable-http` guarded by `LoopbackAuthOriginASGIMiddleware` (constant-time Bearer token via `PERSIANCRAFT_MCP_TOKEN`, loopback-only `Host` DNS-rebinding guard, and loopback-only `Origin` CSRF guard):

```bash
# Default stdio transport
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
| 3 | `project_lint` | Run the 17-rule deterministic `ProjectLinter` (RTL, TASL, safe zones) |
| 4 | `estimate_credits` | Zero-spend dry-run credit estimate + live Credit Governor ledger summary |
| 5 | `preview_frame` | Render/queue zero-credit preview frames at millisecond timestamps |
| 6 | `preview_contact_sheet` | Render/queue a zero-credit `cols x rows` hero contact sheet (`3x2`) |
| 7 | `approve_and_render` | Atomically record hero approval and run the full modular render pipeline |
| 8 | `render_multi_aspect` | Render multiple aspect ratios sequentially reusing Audio CAS (`0` extra TTS credits) |
| 9 | `export_nle_and_platforms` | Export YouTube/Reels/TikTok/Aparat/Telegram publish sheets, disclosure checklists, and a structured timeline summary |
| 10 | `catalog_list` | Inspect available themes, genre capsules, plugins, tones, and scenes |
| 11 | `studio_health` | Return plugin health, credit ledger summary, resources, and runtime profile |

### For AI agents (any model tier)

Start with [`AGENTS.md`](AGENTS.md). The server ships its own workflow as MCP `instructions`
and two resources: `persiancraft://docs/agent-workflow` (the 6-step golden path) and
`persiancraft://docs/video-md` (VIDEO.md grammar with one tested example per capsule).
Safety defaults: `approve_hero=false`, `expected_max_credits=0`, and hero approval needs a real
contact sheet produced by `preview_contact_sheet`. Every error carries `error.details.hint`, and
render results report `video_ready` (true only when a playable MP4 exists and QA passed).

---

## Documentation Map

- **Offline 3D Workstation Guide**: [docs/OFFLINE_3D_BLENDER_WORKFLOW.md](docs/OFFLINE_3D_BLENDER_WORKFLOW.md)
- **Domain Glossary**: [GLOSSARY.md](GLOSSARY.md)
- **C4 Architecture & RAM Blueprint**: [docs/c4/c4-architecture.md](docs/c4/c4-architecture.md)
- **Architecture Decision Records**:
  - [ADR-001: Dual ElevenLabs Protocol (REST Primary + Isolated Read-Only MCP)](docs/adr/ADR-001-dual-elevenlabs-protocol.md)
  - [ADR-002: Persian-First Synthesis (`eleven_v4_turbo` / `eleven_v4`) & Dual-Track Beats](docs/adr/ADR-002-persian-v4-and-v4-turbo.md)
  - [ADR-003: Block-Level Audio CAS & Isolated Hook A/B Variants](docs/adr/ADR-003-block-cas-and-hook-ab.md)
  - [ADR-004: PCM 24 kHz Zero-Drift Stitching & AAC Edit-List Mastering](docs/adr/ADR-004-pcm24k-zero-drift-and-aac-editlist.md)
  - [ADR-005: `LoadCredentialEncrypted` & Atomic 2-Phase Credit Governor](docs/adr/ADR-005-loadcredential-and-credit-governor.md)
  - [ADR-006: Composable Overlay & Ad Engine (`CompositionGraphV1`)](docs/adr/ADR-006-composable-overlay-and-ad-engine.md)
- **Deployment & Config Templates**:
  - [.env.example](.env.example)
  - [deploy/persiancraft-api.service](deploy/persiancraft-api.service) (Zero-Trust API unit)
  - [deploy/persiancraft-render@.service](deploy/persiancraft-render@.service) (Isolated offline render template unit)
  - [deploy/Caddyfile.snippet](deploy/Caddyfile.snippet)
  - [.agents/mcp_config.json.example](.agents/mcp_config.json.example)

---

## Quickstart (Local Development)

Requires **Python >= 3.12**, **`uv`**, **Node 22** (renderer checks), and **FFmpeg** on `PATH`.

```bash
git clone https://github.com/FReak4L/PersianCraft.git
cd PersianCraft

# 1. Sync locked runtime + dev dependencies (add --extra mcp for persiancraft-mcp)
uv sync --locked --extra dev

# 2. Create local untracked .env from template (never commit .env!)
cp .env.example .env
python3 -c "import secrets; print(secrets.token_hex(32))"

# 3. Run full test suite with branch coverage gate & deterministic evals
.venv/bin/pytest -v --cov=persiancraft --cov-branch --cov-fail-under=80
.venv/bin/python -m evals.harness --trials 3
```

Run the API server locally (loopback only, structured JSON logs enabled on startup):

```bash
.venv/bin/uvicorn persiancraft.api.app:create_app --factory --host 127.0.0.1 --port 8765 --workers 1
```

Inspect CLI commands, generate a zero-credit `3x2` contact sheet, or scrape loopback metrics:

```bash
.venv/bin/persiancraft --help
.venv/bin/persiancraft health
.venv/bin/persiancraft render --project demo_project --aspect 9:16 --contact-sheet 3x2
.venv/bin/persiancraft-mcp --help
curl -fsS http://127.0.0.1:8765/metrics | head -n 20
```

---

## Modular 9-Contract Plugin System & HookBus

PersianCraft separates core orchestration from replaceable implementations through **9 runtime-checkable `Protocol` contracts** in `persiancraft/core/plugins.py`:

| # | `PluginKind` | Protocol | Responsibility |
| :--- | :--- | :--- | :--- |
| 1 | `director` | `DirectorProvider` | Script, `VIDEO.md` round-trip, and dual-track Persian beat handoff |
| 2 | `voice` | `VoiceProvider` | Credit estimation & TTS synthesis (REST primary + local fallbacks) |
| 3 | `aligner` | `AlignerProvider` | `token_crosswalk` -> `WordTimelineV1` |
| 4 | `media` | `MediaProvider` | Fail-closed asset ingestion, commercial matting & TASL license check |
| 5 | `overlay` | `OverlayProvider` | Watermarks, sponsor banners, ads, QR, CTA, HTML |
| 6 | `audio_master` | `AudioMasterProvider` | 2-pass LUFS `-14.0` mastering, BGM & ad ducking |
| 7 | `render` | `RenderBackend` | `CompositionGraphV1` -> hardened Chrome CDP + FFmpeg render args |
| 8 | `qa_critic` | `QACriticProvider` | Safe-zone, RTL orthography, golden media & compliance linter |
| 9 | `export` | `ExportPublishProvider` | Multi-platform publish sheets (YouTube, Reels, TikTok, Aparat, Telegram, disclosure checklists) & timeline summary |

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
| Dual-unit `systemd` (`api` / `render@`) | `1.6G` / `2.2G` | `1.6G` / `3.2G` | Enforced via cgroup v2 (`OOMPolicy=stop`) |
| `x264_threads` / `x264_rc_lookahead` | `2` / `20` | `3` / `30` | Active keys in `config/runtime_profiles.json` |
| Still Matting Default (`commercial_matting`) | `modnet` (Apache-2.0) | `birefnet-general-lite` (MIT) | Configured in `config/plugins.json` (`enable_cpu_mem_arena=False`) |
| `PERSIANCRAFT_MIN_FREE_RAM_MIB` | `400` | `400` | Resource Governor minimum free RAM floor |
| `PERSIANCRAFT_BIREFNET_MIN_FREE_RAM_GIB` | `3.2` | `2.6` | `birefnet-general-lite` admitted only above floor |

---

## Hardened Zero-Trust Production Deployment

1. **Seal Secrets with `systemd-creds`** (zero plaintext keys on disk):
   ```bash
   sudo install -d -m 0700 /etc/credstore.encrypted
   printf '%s' '<YOUR_ELEVENLABS_API_KEY>' | sudo systemd-creds encrypt \
     --name=elevenlabs_api_key - /etc/credstore.encrypted/persiancraft-elevenlabs.cred
   openssl rand -hex 32 | tr -d '\n' | sudo systemd-creds encrypt \
     --name=session_secret - /etc/credstore.encrypted/persiancraft-session.cred
   ```
2. **Install Dual-Unit Zero-Trust `systemd` Services:** Copy [deploy/persiancraft-api.service](deploy/persiancraft-api.service) (`InaccessiblePaths` blocks `.env` and Chrome/FFmpeg; shipped 4 GiB default `PERSIANCRAFT_RUNTIME_PROFILE=4gb_safe`, `MemoryHigh=700M`, `MemoryMax=950M`) and [deploy/persiancraft-render@.service](deploy/persiancraft-render@.service) (`PrivateNetwork=yes`, static `persiancraft-render` user + shared `persiancraft-ipc` group, shipped 4 GiB default `PERSIANCRAFT_RUNTIME_PROFILE=4gb_safe`, `MemoryHigh=1.9G`, `MemoryMax=2.3G`, combined `3.25G`) to `/etc/systemd/system/`, verify directory ownership/permissions (`data/` `0700`, `assets/` `0750`, `queue/` `2770`, `backups/` `0700`), then run:
   ```bash
   sudo systemctl daemon-reload
   sudo systemctl enable --now persiancraft-api.service
   ```
   > **6 GiB VPS Drop-In Override (`6gb_studio`):** Shipped units default safely to `4gb_safe` (`API: 700M/950M`, `Render: 1.9G/2.3G`). On a 6+ GiB host, install systemd override drop-ins (`sudo systemctl edit persiancraft-api.service` with `PERSIANCRAFT_RUNTIME_PROFILE=6gb_studio`, `MemoryHigh=1.2G`, `MemoryMax=1.6G`; and `sudo systemctl edit persiancraft-render@.service` with `PERSIANCRAFT_RUNTIME_PROFILE=6gb_studio`, `MemoryHigh=2.6G`, `MemoryMax=3.2G`), then reload and restart.
3. **Configure Caddy HTTPS:** Import [deploy/Caddyfile.snippet](deploy/Caddyfile.snippet) with your domain (TLS 1.3, `50MB` max upload, strict CSP/HSTS/`nosniff`, forwarding `X-Real-IP` to `127.0.0.1:8765`; `/metrics` stays blocked to non-loopback callers).
4. **Verify Readiness & Smoke Test (0 Credits):**
   ```bash
   curl -fsS http://127.0.0.1:8765/api/v1/health/ready | python3 -m json.tool
   curl -fsS -H "xi-api-key: ${PERSIANCRAFT_ELEVENLABS_API_KEY}" \
     https://api.elevenlabs.io/v1/user/subscription | python3 -m json.tool | head -n 15
   ```

---

## Quality, Security & Supply-Chain Verification Suite

```bash
# 1. Static analysis, typing & workflow supply-chain audit
uvx ruff==0.17.7 check .
uvx ty==1.4.0 check persiancraft evals tests/property tests/contract --python .venv/bin/python
uvx zizmor==1.33.1 .github/workflows/

# 2. Full TDD + Hypothesis stateful/brand-pack fuzzing + Schemathesis v4 OpenAPI fuzzing + branch coverage
.venv/bin/pytest -v --cov=persiancraft --cov-branch --cov-fail-under=80

# 3. Deterministic Persian & compliance golden evals (pass^3 = 1.00)
.venv/bin/python -m evals.harness --trials 3

# 4. Dependency CVE scan & CycloneDX 1.5 SBOM export
osv-scanner scan --lockfile=uv.lock
uv export --locked --all-extras --format cyclonedx1.5 --preview-features sbom-export -o sbom.cdx.json
```
