# PersianCraft Studio (`v1.0.0`)

**PersianCraft Studio** is a standalone, ultra-modular, Persian-first vertical video (`1080x1920`, 9:16) and YouTube Shorts / Reels / TikTok engine engineered to run reliably inside a hardened **6 GiB VPS** (`<70 MiB` idle control plane).

It combines dual-track Persian script beats (`display_text` + `tts_text`), 5 Persian speech-tone presets, full late-2026 ElevenLabs integration with Block-Level Audio CAS + commercial-safe local DSP/TTS/aligner/matting fallbacks, an atomic 2-phase SQLite WAL Credit Governor, 9 hot-swappable plugin contracts, a Composable Overlay & Monetization Engine (`CompositionGraphV1`), Zero-Trust dual-unit `systemd` isolation, YouTube/EU AI Act 2026 compliance gates, pure-ASGI observability, deterministic `evals/` (`pass^3 = 1.00`), real FFmpeg Golden Media QA, and supply-chain hardened CI.

---

## Architecture Overview (`v1.0.0`)

```mermaid
flowchart LR
  UI[RTL Admin Web Shell / CLI / API] --> ASGI[Pure ASGI Observability + Security Headers]
  ASGI --> Gov[SQLite WAL 2-Phase Credit Governor + Resource Governor]
  Gov --> NLP[Persian NLP: Shekar / G2P / 5 Tones / R17-R18 Linter]
  NLP --> Voice[ElevenLabs v4/Music/Scribe/Dubbing + Local Fallbacks + Audio CAS]
  Voice --> DSP[2-Pass LUFS -14 / Rubberband / DeepFilterNet3 / Silero VAD]
  DSP --> Comp[CompositionGraphV1: BrandKit, Watermarks, Sponsors, Safe-Zones]
  Comp --> Render[Diskless Node 22 CDP + Hardened FFmpeg Render Unit]
  Render --> QA[FFmpeg Golden QA SSIM/LUFS + YouTube/C2PA/EU AI Act Export]
```

---

## Key Capabilities Shipped Through `v1.0.0`

| Layer | Highlights |
| :--- | :--- |
| **Persian Linguistics & RTL** | Dual-track beats (`display_text` + `tts_text`), 5 tone presets (`tehran_conversational`, `storyteller`, `news_fast`, `educational`, `whisper_hook`), `Shekar` / `PersianG2pTiny` / `ParsiNormTtsVerbalizer`, W3C ALREQ RTL CSS (`Vazirmatn` `ss01`), `R17`/`R18` orthography & safe-zone linter |
| **Voice, Music & Local DSP** | Late-2026 ElevenLabs (`eleven_v4_turbo`/`eleven_v4`, `audio_effects`, `history/download`, bidirectional stitching, `music_v2_5` `chunks[]`/`multipart/mixed`, `scribe_v3` WER QA, `dubbing_v2`, Dec-31 legacy voice sunset guard) + commercial-safe local fallbacks (`tiny_ava_v2`, `DeepFilterNet3`, `SileroVadSegmenter`, `FasterWhisperStableTsAligner`, `CommercialMattingProvider` `modnet`/`birefnet-general-lite`, 2-pass `loudnorm` + `rubberband`, CIELAB `taste_profiler`) |
| **Composable Overlays & Ads** | Independent of Audio CAS (0 credits spent to change logos, watermarks, BrandKits, sponsor lower-thirds, mid-roll ads, QR promos, or CTA cards); automatic BGM ducking & paid-promotion disclosure |
| **Zero-Trust & Compliance** | Dual-unit `systemd` (`persiancraft-api.service` + `persiancraft-render.service`) with `LoadCredentialEncrypted`, off-loop DNS-pinned `ssrf_safe_fetch` (IDNA + gzip-bomb guard), `UTS #55` confusable checks, FFmpeg `-protocol_whitelist file,pipe`, YouTube disclosure API (`api_v3_status_patch` / `api_v3_paid_placement_details`), opt-in C2PA, EU AI Act Art. 50, paired SQLite migrations (`SCHEMA_VERSION = 2`), `/api/v1/health/ready` |
| **Observability & Evals** | Pure-ASGI request-ID correlation (rejecting secret-like IDs), true end-of-body streaming/SSE metrics, loopback-only Prometheus `/metrics`, startup JSON logging with secret redaction, 10-case deterministic `evals/` (`pass^3 = 1.00`), real FFmpeg Golden Media QA (`SSIM >= 0.98`, `blackdetect`, `freezedetect`, `-14 LUFS`) |
| **Quality & Supply Chain** | Zero-diagnostic `Astral ty 1.4`, `Ruff`, `Oxlint`, `Hypothesis` stateful `RuleBasedStateMachine`, `Schemathesis v4` ASGI OpenAPI fuzzing (43 non-SSE routes, zero cloud spend), `>=80%` branch coverage gate, SHA-pinned Actions + `actions.lock` v0.0.3 (`zizmor=0`), `Renovate` 7-day release-age cooldown, 3-job Nightly Deep QA + `OSV-Scanner` + CycloneDX 1.5 SBOM |

---

## Documentation Map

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
  - [deploy/persiancraft-render.service](deploy/persiancraft-render.service) (Isolated diskless render unit)
  - [docs/legacy/persiancraft.service](docs/legacy/persiancraft.service) (Deprecated single-unit legacy reference)
  - [deploy/Caddyfile.snippet](deploy/Caddyfile.snippet)
  - [.agents/mcp_config.json.example](.agents/mcp_config.json.example)

---

## Quickstart (Local Development)

Requires **Python >= 3.12**, **`uv`**, **Node 22** (renderer checks), and **FFmpeg** on `PATH`.

```bash
git clone https://github.com/FReak4L/PersianCraft.git
cd PersianCraft

# 1. Sync locked runtime + dev dependencies
uv sync --frozen --extra dev

# 2. Create local untracked .env from template (never commit .env!)
cp .env.example .env
python3 -c "import secrets; print(secrets.token_hex(32))"

# 3. Run full test suite with branch coverage gate & deterministic evals
.venv/bin/pytest -v --cov=persiancraft --cov-branch --cov-fail-under=80
.venv/bin/python -m evals.harness --trials 3
```

Run the API server locally (loopback only, structured JSON logs enabled on startup):

```bash
.venv/bin/uvicorn persiancraft.api.app:app --host 127.0.0.1 --port 8765 --workers 1
```

Scrape loopback Prometheus metrics or inspect CLI commands:

```bash
curl -fsS http://127.0.0.1:8765/metrics | head -n 20
.venv/bin/persiancraft --help
```

---

## Modular 9-Contract Plugin System & HookBus

PersianCraft separates core orchestration from replaceable implementations through **9 runtime-checkable `Protocol` contracts** in `persiancraft/core/plugins.py`:

| # | `PluginKind` | Protocol | Responsibility |
| :--- | :--- | :--- | :--- |
| 1 | `director` | `DirectorProvider` | Script & dual-track Persian beat handoff |
| 2 | `voice` | `VoiceProvider` | Credit estimation & TTS synthesis (REST primary + local fallbacks) |
| 3 | `aligner` | `AlignerProvider` | `token_crosswalk` -> `WordTimelineV1` |
| 4 | `media` | `MediaProvider` | Fail-closed asset ingestion & TASL commercial license check |
| 5 | `overlay` | `OverlayProvider` | Watermarks, sponsor banners, ads, QR, CTA, HTML |
| 6 | `audio_master` | `AudioMasterProvider` | 2-pass LUFS `-14.0` mastering, BGM & ad ducking |
| 7 | `render` | `RenderBackend` | `CompositionGraphV1` -> hardened FFmpeg render args |
| 8 | `qa_critic` | `QACriticProvider` | Safe-zone, RTL orthography, golden media & compliance linter |
| 9 | `export` | `ExportPublishProvider` | Final bundle + YouTube/C2PA/EU AI Act disclosure payload |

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

Set `PERSIANCRAFT_RUNTIME_PROFILE` in `.env` or your systemd unit:

| Setting | `4gb_safe` | `6gb_studio` (Default) | Notes |
| :--- | :--- | :--- | :--- |
| `PERSIANCRAFT_RUNTIME_PROFILE` | `4gb_safe` | `6gb_studio` | Switches render concurrency & matting policy |
| Dual-unit `systemd` (`api` + `render`) | `1.8G` / `2.2G` | `2.8G` / `3.4G` | Enforced via cgroup v2 (`OOMPolicy=stop`) |
| `PERSIANCRAFT_MIN_FREE_RAM_MIB` | `400` | `400` | Resource Governor minimum free RAM floor |
| `PERSIANCRAFT_MIN_FREE_DISK_GIB` | `2.0` | `2.0` | Resource Governor minimum free disk floor |
| `PERSIANCRAFT_BIREFNET_MIN_FREE_RAM_GIB` | Disabled | `2.6` | Local `birefnet-general-lite` admitted only above floor |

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
2. **Install Dual-Unit Zero-Trust `systemd` Services (Recommended):** Copy [deploy/persiancraft-api.service](deploy/persiancraft-api.service) and [deploy/persiancraft-render.service](deploy/persiancraft-render.service) to `/etc/systemd/system/`, verify directory ownership on `data/`, `assets/`, and `backups/`, then run:
   ```bash
   sudo systemctl daemon-reload
   sudo systemctl enable --now persiancraft-api.service persiancraft-render.service
   ```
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

# 2. Full TDD + Hypothesis stateful + Schemathesis v4 OpenAPI fuzzing + branch coverage
.venv/bin/pytest -v --cov=persiancraft --cov-branch --cov-fail-under=80

# 3. Deterministic 10-case Persian & compliance golden evals (pass^3 = 1.00)
.venv/bin/python -m evals.harness --trials 3

# 4. Dependency CVE scan & CycloneDX 1.5 SBOM export
osv-scanner scan --lockfile=uv.lock
uv export --frozen --all-extras --format cyclonedx1.5 --preview-features sbom-export -o sbom.cdx.json
```
