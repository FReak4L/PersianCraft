# PersianCraft Studio

**PersianCraft Studio** is a standalone, ultra-modular, Persian-first vertical video (`1080x1920`, 9:16) and YouTube Shorts / Reels / TikTok engine designed to run reliably inside a hardened 6 GiB VPS footprint.

It combines dual-track Persian script beats (`display_text` + `tts_text`), deterministic ElevenLabs PCM 24 kHz synthesis with Block-Level Content-Addressed Storage (CAS), zero-body-spend Hook A/B variants, an atomic 2-phase SQLite WAL Credit Governor, 9 hot-swappable plugin contracts, a Composable Overlay & Monetization Engine (watermarks, BrandKits, sponsor banners, mid-roll ads, QR promos, CTA end-cards), and YouTube 2026 synthetic/paid-promotion compliance gates.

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
  - [deploy/persiancraft.service](deploy/persiancraft.service)
  - [deploy/Caddyfile.snippet](deploy/Caddyfile.snippet)
  - [.agents/mcp_config.json.example](.agents/mcp_config.json.example)

---

## Quickstart (Local Development)

Requires **Python >= 3.12** and **FFmpeg** on `PATH`.

```bash
cd /opt/persiancraft

# 1. Create isolated virtual environment & install editable package + dev tools
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Create local untracked .env from template (never commit .env!)
cp .env.example .env
# Generate a local dev session secret (replace placeholder in .env):
python3 -c "import secrets; print(secrets.token_hex(32))"

# 3. Verify package imports & run test suite
pytest
```

Run the API server locally (loopback only):

```bash
uvicorn persiancraft.api.app:app --host 127.0.0.1 --port 8765 --workers 1
```

Or inspect available CLI subcommands:

```bash
persiancraft --help
```

---

## Modular 9-Contract Plugin System & HookBus

PersianCraft separates core orchestration from replaceable implementations through **9 runtime-checkable `Protocol` contracts** in `persiancraft/core/plugins.py`:

| # | `PluginKind` | Protocol | Responsibility |
| --- | --- | --- | --- |
| 1 | `director` | `DirectorProvider` | Script & dual-track Persian beat handoff |
| 2 | `voice` | `VoiceProvider` | Credit estimation & TTS synthesis (REST primary) |
| 3 | `aligner` | `AlignerProvider` | `token_crosswalk` -> `WordTimelineV1` |
| 4 | `media` | `MediaProvider` | Asset ingestion & TASL commercial license check |
| 5 | `overlay` | `OverlayProvider` | Watermarks, sponsor banners, ads, QR, CTA, HTML |
| 6 | `audio_master` | `AudioMasterProvider` | LUFS `-14.0` mastering, BGM & ad ducking |
| 7 | `render` | `RenderBackend` | `CompositionGraphV1` -> FFmpeg render args |
| 8 | `qa_critic` | `QACriticProvider` | Safe-zone, RTL orthography & compliance linter |
| 9 | `export` | `ExportPublishProvider` | Final bundle + YouTube disclosure checklist |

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

# Hot-override enabled/priority/config at runtime via config/plugins.json or API:
registry.configure("custom_brand_badge", priority=20, config_patch={"theme": "dark"})

# Subscribe to any of the 8 async HookBus lifecycle events without editing core:
bus = HookBus()

async def inject_audit_tag(payload: dict) -> dict:
    payload.setdefault("tags", []).append("studio-reviewed")
    return payload

bus.subscribe(HookEvent.BEFORE_COMPOSE_LAYERS, "audit_tagger", inject_audit_tag, priority=50)
```

---

## Adding Custom Watermarks, BrandKits & Sponsor/Ad Overlays

Overlays compile into `CompositionGraphV1` independently of Audio CAS, so changing watermarks or rotating sponsors burns **0 ElevenLabs credits**.

```python
from persiancraft.core.domain import (
    AdCampaignSpec,
    AnchorPosition,
    BrandKitSpec,
    OverlayLayerSpec,
    OverlayLayerType,
    SafeZonePolicy,
    TimeWindowMs,
)

# 1. Persistent channel watermark in a BrandKit
channel_kit = BrandKitSpec(
    id="persian_tech_daily",
    name="Persian Tech Daily",
    default_lang="fa",
    default_model_id="eleven_v4_turbo",
    safe_zone_profile="universal",
    watermark_layer=OverlayLayerSpec(
        id="wm_channel_logo",
        layer_type=OverlayLayerType.WATERMARK,
        anchor=AnchorPosition.TOP_LEFT,
        margin_x=48,
        margin_y=240,
        z_index=80,
        opacity=0.85,
        safe_zone_policy=SafeZonePolicy.STRICT,
        asset_ref="assets/brands/logo.png",
    ),
)

# 2. Time-boxed sponsor lower-third + QR promo (auto-triggers paid placement disclosure + BGM ducking)
sponsor_campaign = AdCampaignSpec(
    id="acme_spring_promo",
    name="Acme Hosting Spring Promo",
    sponsor_name="Acme Hosting",
    placement="lower_third",
    cta_text="کد تخفیف: SHORT20",
    promo_code="SHORT20",
    qr_target_url="https://sponsor.example.com/short20",
    audio_duck_db=-6.0,
    sets_paid_product_placement=True,
    layers=[
        OverlayLayerSpec(
            id="ad_lower_third",
            layer_type=OverlayLayerType.SPONSOR_BANNER,
            anchor=AnchorPosition.BOTTOM_CENTER,
            margin_x=48,
            margin_y=420,
            z_index=120,
            time_window=TimeWindowMs(start_ms=8000, end_ms=16000),
            safe_zone_policy=SafeZonePolicy.STRICT,
            is_paid_promotion=True,
            audio_duck_db=-6.0,
            props={"title": "Acme Hosting", "code": "SHORT20"},
        )
    ],
)
```

---

## Hardware & RAM Profiles (`4gb_safe` vs `6gb_studio`)

Set `PERSIANCRAFT_RUNTIME_PROFILE` in `.env` or `deploy/persiancraft.service`:

| Setting | `4gb_safe` | `6gb_studio` (Default) | Notes |
| --- | --- | --- | --- |
| `PERSIANCRAFT_RUNTIME_PROFILE` | `4gb_safe` | `6gb_studio` | Switches render concurrency & matting policy |
| systemd `MemoryHigh` / `MemoryMax` | `1.8G` / `2.2G` | `2.8G` / `3.4G` | Enforced via cgroup v2 (`OOMPolicy=stop`) |
| `PERSIANCRAFT_MIN_FREE_RAM_MIB` | `400` | `400` | Resource Governor minimum free RAM floor |
| `PERSIANCRAFT_MIN_FREE_DISK_GIB` | `2.0` | `2.0` | Resource Governor minimum free disk floor |
| `PERSIANCRAFT_BIREFNET_MIN_FREE_RAM_GIB` | Disabled | `2.6` | Local BiRefNet matting admitted only above threshold |

---

## Hardened Production Deployment

1. **Seal Secrets with `systemd-creds`** (zero plaintext keys on disk):
   ```bash
   sudo install -d -m 0700 /etc/credstore.encrypted
   printf '%s' '<YOUR_ELEVENLABS_API_KEY>' | sudo systemd-creds encrypt \
     --name=elevenlabs_api_key - /etc/credstore.encrypted/persiancraft-elevenlabs.cred
   openssl rand -hex 32 | tr -d '\n' | sudo systemd-creds encrypt \
     --name=session_secret - /etc/credstore.encrypted/persiancraft-session.cred
   ```
2. **Install the Hardened systemd Unit**: Copy [deploy/persiancraft.service](deploy/persiancraft.service) to `/etc/systemd/system/persiancraft.service`, verify `User`/`Group` permissions on `data/`, `assets/`, and `backups/`, then run `sudo systemctl daemon-reload && sudo systemctl enable --now persiancraft.service`.
3. **Configure Caddy HTTPS**: Import [deploy/Caddyfile.snippet](deploy/Caddyfile.snippet) with your real domain (enforces TLS 1.3, `50MB` max upload size, strict CSP/HSTS/`nosniff`, and forwards `X-Real-IP` to `127.0.0.1:8765`).
4. **Optional Project-Local MCP (Dev Only)**: If you want read-only ElevenLabs voice/model discovery inside local dev sessions, use [.agents/mcp_config.json.example](.agents/mcp_config.json.example). Never merge it into global host MCP configs and never enable paid TTS tools on MCP.

---

## ElevenLabs Safe Smoke Test

Before synthesizing full Shorts, run a minimal single-block smoke test with tight credit caps (`PERSIANCRAFT_MAX_CHARS_PER_REQUEST=200`, `PERSIANCRAFT_SYNTHESIS_KILL_SWITCH=false`):

```bash
# 1. Confirm settings resolve your credential cleanly without printing it
python3 -c '
from persiancraft.core.settings import Settings
s = Settings()
print("profile:", s.runtime_profile)
print("kill_switch:", s.synthesis_kill_switch)
print("api_key_loaded:", bool(s.get_elevenlabs_api_key()))
print("caps:", s.max_chars_per_request, s.max_credits_per_job, s.daily_credit_cap)
'

# 2. Verify read-only connectivity (0 credits spent)
curl -fsS -H "xi-api-key: ${PERSIANCRAFT_ELEVENLABS_API_KEY}" \
  https://api.elevenlabs.io/v1/user/subscription | python3 -m json.tool | head -n 15
```

Then run a single short Persian beat through PersianCraft's CLI/API and re-run the exact same beat to verify that the second execution returns `CAS_HIT` with **0 additional credits** charged in `data/persiancraft.db`.

---

## Running Tests, Linting & Security Checks

```bash
# Unit & integration test suite
pytest -v

# Static analysis + Ruff security rules (E, F, I, UP, B, SIM, S)
ruff check .

# Format check
ruff format --check .

# Secret leak scan (must report 0 leaks)
gitleaks detect --source . --no-git --redact
```
