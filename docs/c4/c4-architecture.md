# PersianCraft Studio — C4 Architecture & Runtime Blueprint

This document defines the C4 Level 1 (System Context), Level 2 (Container), and Level 3 (Component) architecture of **PersianCraft Studio**, alongside its 2-Phase Credit Ledger sequence, `JobStage` state machine, and 6 GiB RAM resource budget.

All domain terms align strictly with [GLOSSARY.md](../../GLOSSARY.md) and the canonical contracts in `persiancraft/core/`.

---

## C4 Level 1 — System Context

```mermaid
flowchart TD
    creator["Creator / Studio Operator (HTTPS Browser or CLI)"]
    caddy["Caddy Reverse Proxy (TLS 1.3 + CSP/HSTS + 50MB Cap)"]
    studio["PersianCraft Studio (Standalone Persian-First 9:16 Video Engine)"]
    el_rest["ElevenLabs Cloud REST API (Primary TTS: PCM 24kHz + Timestamps)"]
    el_mcp["ElevenLabs Optional MCP (Project-Local Read-Only Discovery)"]
    stock["Stock & Local Media Sources (TASL-Verified Assets)"]
    credstore["systemd Encrypted CredStore (LoadCredentialEncrypted)"]
    targets["Publishing Targets (YouTube Shorts / Reels / TikTok Bundles)"]

    creator -->|"HTTPS (studio.example.com)"| caddy
    caddy -->|"Loopback HTTP (127.0.0.1:8765 + X-Real-IP)"| studio
    credstore -->|"Runtime Decrypted Secrets ($CREDENTIALS_DIRECTORY)"| studio
    studio -->|"Credit-Gated Synthesis (REST + Seed + PCM 24kHz)"| el_rest
    studio -.->|"Dev Discovery Only (enabledTools Allowlist)"| el_mcp
    studio -->|"Commercial License & TASL Validation"| stock
    studio -->|"1080x1920 MP4 + Clean Plate + Disclosure Checklist"| targets
```

---

## C4 Level 2 — Container Architecture

```mermaid
flowchart TD
    subgraph host["Standalone Host Boundary (Dual-Unit systemd cgroup v2: api 1.6G / render@ 3.2G)"]
        api["FastAPI & Studio Web UI Container (Uvicorn Single Worker, Argon2id Auth)"]
        core["Core Orchestrator (ProjectSpecV1, PluginRegistry, HookBus, JobStage FSM)"]
        overlay["Composable Overlay & Ad Engine (BrandKit + AdCampaign + Safe-Zone Linter -> CompositionGraphV1)"]
        ledger["Credit Governor & 2-Phase Ledger (SQLite WAL: RESERVED -> COMMITTED / RELEASED)"]
        cas["Block-Level Audio CAS & PCM 24kHz Stitcher (assets/audio_cas, Hook Block 0 Isolation)"]
        worker["Media, FFmpeg Render & Audio Master Worker (LUFS -14, Ducking, AAC-LC Faststart)"]
        resgov["Resource Governor (RAM / Disk / BiRefNet >=2.6 GiB Admission Gate)"]
        sqlite[("SQLite WAL Store (data/persiancraft.db)")]
        fs[("Isolated Storage (assets/, backups/, config/plugins.json)")]
    end

    proxy["Caddy Reverse Proxy (50MB Upload Cap)"]
    el_api["ElevenLabs REST API (https://api.elevenlabs.io)"]
    creds["systemd LoadCredentialEncrypted"]

    proxy -->|"HTTP + X-Real-IP"| api
    creds -->|"elevenlabs_api_key + session_secret"| api
    api --> core
    core --> overlay
    core --> ledger
    core --> cas
    core --> resgov
    resgov -->|"Admit / Defer Render"| worker
    overlay -->|"CompositionGraphV1"| worker
    cas -->|"Stitched PCM 24kHz + WordTimelineV1"| worker
    ledger --> sqlite
    core --> sqlite
    cas --> fs
    worker --> fs
    ledger -->|"Authorized Spend Only"| el_api
    el_api -->|"PCM 24kHz + Alignment JSON"| cas
```

---

## C4 Level 3 — Component Diagram (9 Plugin Contracts, HookBus & Composable Overlay Engine)

### 3.1 Nine Hot-Swappable Plugin Contracts & HookBus

`PluginRegistry` (`persiancraft/core/plugins.py`) manages nine `@runtime_checkable` `Protocol` contracts with runtime enable/disable, priority ranking, tiered fallback (`resolve_chain`), and `config/plugins.json` overrides. `HookBus` (`persiancraft/core/hooks.py`) dispatches eight deterministic priority-ordered async lifecycle events with non-critical error isolation.

```mermaid
flowchart LR
    subgraph kernel["PersianCraft Core Kernel"]
        spec["ProjectSpecV1 (Beats, AudioConfig, Overlays, Disclosure)"]
        reg["PluginRegistry (resolve / resolve_chain / hot-configure)"]
        bus["HookBus (8 Lifecycle Events, Priority-Ordered)"]
    end

    subgraph contracts["9 Hot-Swappable Plugin Contracts (PluginKind)"]
        p1["1. DirectorProvider (director) - Script & Beat Handoff"]
        p2["2. VoiceProvider (voice) - ElevenLabs REST + Credit Estimator"]
        p3["3. AlignerProvider (aligner) - token_crosswalk -> WordTimelineV1"]
        p4["4. MediaProvider (media) - Asset & TASL Commercial Validation"]
        p5["5. OverlayProvider (overlay) - Watermark, Sponsor, Ad, QR, CTA, HTML"]
        p6["6. AudioMasterProvider (audio_master) - LUFS -14, BGM & Ad Ducking"]
        p7["7. RenderBackend (render) - CompositionGraphV1 -> FFmpeg Args"]
        p8["8. QACriticProvider (qa_critic) - Safe-Zone, RTL & Compliance Linter"]
        p9["9. ExportPublishProvider (export) - Bundle + YouTube Disclosure Gate"]
    end

    subgraph hooks["HookBus Lifecycle Points (HookEvent)"]
        h1["before_script_lock"]
        h2["before_tts_spend"]
        h3["after_audio_commit"]
        h4["before_compose_layers"]
        h5["after_compose_layers"]
        h6["before_render"]
        h7["after_render"]
        h8["before_export"]
    end

    spec --> reg
    reg --> p1
    reg --> p2
    reg --> p3
    reg --> p4
    reg --> p5
    reg --> p6
    reg --> p7
    reg --> p8
    reg --> p9

    bus --> h1
    bus --> h2
    bus --> h3
    bus --> h4
    bus --> h5
    bus --> h6
    bus --> h7
    bus --> h8

    p1 -.-> h1
    p2 -.-> h2
    p3 -.-> h3
    p5 -.-> h4
    p5 -.-> h5
    p7 -.-> h6
    p7 -.-> h7
    p9 -.-> h8
```

### 3.2 Composable Overlay & Monetization Engine

Watermarks, logos, sponsor lower-thirds, pre-roll/mid-roll ad cards, QR promos, CTA end-cards, progress bars, RTL Persian captions, and sandboxed custom HTML layers compile deterministically into `CompositionGraphV1` **without touching or invalidating Audio CAS**.

```mermaid
flowchart TD
    base["Base 9:16 Video Canvas (1080x1920 @ 30/60 FPS)"]
    bk["BrandKitSpec (watermark_layer + default_overlays + safe_zone_profile)"]
    ad["AdCampaignSpec (Active Date Window + preroll/midroll/lower_third/endcard + audio_duck_db)"]
    proj["ProjectSpecV1.custom_overlays (Project-Specific Layers)"]
    beat["BeatSpec.beat_overlays (Beat-Scoped Layers)"]
    sys["System Layers (rtl_captions from WordTimelineV1 + optional safe_zone_mask)"]

    h_pre["HookEvent: before_compose_layers"]
    resolver["Anchor & RectPx Resolver (1080x1920 Coordinates + z_index 0..1000 Sort)"]
    linter["Safe-Zone Linter (youtube_shorts / instagram_reels / tiktok / universal; strict/warn/exempt)"]
    compliance["Compliance Propagator (sets auto_paid_placement_triggered & audio_duck_windows)"]
    h_post["HookEvent: after_compose_layers"]
    graph["CompositionGraphV1 (Deterministic Layer Tree + Clean-Plate Switch)"]
    ov_plug["OverlayProvider Plugins (build_render_descriptor)"]
    render["RenderBackend + AudioMasterProvider (FFmpeg Filtergraph)"]

    base --> h_pre
    bk --> h_pre
    ad --> h_pre
    proj --> h_pre
    beat --> h_pre
    sys --> h_pre
    h_pre --> resolver
    resolver --> linter
    linter --> compliance
    compliance --> h_post
    h_post --> graph
    graph --> ov_plug
    ov_plug --> render
```

---

## 2-Phase Credit Ledger & Block-Level CAS Flow

Every paid synthesis call is fail-closed: `synthesis_kill_switch`, per-request, per-job, and daily caps are checked inside a SQLite WAL transaction before any network I/O occurs. Block 0 (`is_hook_block=True`) is hashed independently from Body blocks (`block_index >= 1`) so Hook A/B iterations produce `CAS_HIT` on all Body audio.

```mermaid
sequenceDiagram
    participant Orch as "Core Orchestrator"
    participant Bus as "HookBus"
    participant CAS as "Block Audio CAS"
    participant Gov as "Credit Governor (SQLite WAL)"
    participant EL as "ElevenLabs REST API"

    Orch->>CAS: "Lookup SHA-256 cache_key per AudioBlockSpec"
    alt "CAS Hit (e.g., unchanged Body blocks during Hook A/B)"
        CAS-->>Orch: "Return cached PCM 24kHz + Alignment JSON (0 credits)"
    else "CAS Miss"
        Orch->>Bus: "Emit before_tts_spend (estimated_credits)"
        Orch->>Gov: "Reserve credits (check kill_switch + request/job/daily caps)"
        alt "Kill-Switch Active or Cap Exceeded"
            Gov-->>Orch: "Reject (Fail-Closed, 0 network calls)"
        else "Budget Approved"
            Gov-->>Orch: "Ledger Row = RESERVED (WAL committed)"
            Orch->>EL: "POST /v1/text-to-speech/{voice_id}/with-timestamps (pcm_24000, seed)"
            alt "HTTP 200 OK"
                EL-->>Orch: "Raw PCM 24kHz bytes + character alignment"
                Orch->>CAS: "Atomic write-temp-rename into assets/audio_cas/"
                Orch->>Gov: "Transition Ledger Row: RESERVED -> COMMITTED"
                Orch->>Bus: "Emit after_audio_commit"
            else "HTTP Error / Timeout"
                EL-->>Orch: "Error / Timeout"
                Orch->>Gov: "Transition Ledger Row: RESERVED -> RELEASED (refund)"
            end
        end
    end
```

---

## Job Lifecycle State Machine (`JobStage`)

```mermaid
stateDiagram-v2
    [*] --> DRAFT
    DRAFT --> PREVIEW_LOCAL : "Local timing & layout preview (0 cloud credits)"
    PREVIEW_LOCAL --> SCRIPT_LOCKED : "Creator locks script (before_script_lock)"
    DRAFT --> SCRIPT_LOCKED : "Direct lock"
    SCRIPT_LOCKED --> BUDGET_RESERVED : "2-phase WAL credit reservation"
    BUDGET_RESERVED --> CAS_HIT : "All AudioBlocks present in CAS"
    BUDGET_RESERVED --> CALLING_CLOUD : "1+ AudioBlocks require synthesis"
    CALLING_CLOUD --> CAS_COMMITTED : "Atomic CAS write + ledger COMMITTED"
    CAS_HIT --> ALIGNED : "Merge cached alignment -> WordTimelineV1"
    CAS_COMMITTED --> ALIGNED : "token_crosswalk -> WordTimelineV1"
    ALIGNED --> MEDIA_READY : "Assets validated (TASL + safe paths)"
    MEDIA_READY --> RENDERED : "CompositionGraphV1 rendered via FFmpeg"
    RENDERED --> MASTERED : "LUFS -14 + BGM/Ad ducking + AAC-LC mux"
    MASTERED --> QA_PASS : "QACriticProvider 0 errors"
    QA_PASS --> EXPORTED : "Bundle + Disclosure Checklist emitted"

    BUDGET_RESERVED --> FAILED : "Cap exceeded or kill-switch"
    CALLING_CLOUD --> FAILED : "Provider error (credits RELEASED)"
    MEDIA_READY --> FAILED : "License / TASL or Resource Governor rejection"
    RENDERED --> FAILED : "FFmpeg failure or OOM guard"
    MASTERED --> FAILED : "Audio drift / clipping gate"
    QA_PASS --> FAILED : "Safe-zone or compliance ERROR"
    FAILED --> [*]
    EXPORTED --> [*]
```

---

## 6 GiB Studio vs 4 GiB Safe RAM Budget

PersianCraft Studio is engineered to coexist cleanly on a single VPS without starving host services or triggering kernel OOM kills. Enforced at both the OS boundary (`deploy/persiancraft-api.service` and `deploy/persiancraft-render@.service` cgroup v2 limits) and application admission layer (`Settings` Resource Governor).

| Subsystem / Boundary | `4gb_safe` Profile | `6gb_studio` Profile (Default) | Enforcement Mechanism |
| --- | --- | --- | --- |
| OS + Caddy + Host Services | ~1.2 GiB | ~1.5 GiB | Host reservation |
| PersianCraft API + SQLite WAL + Registry | ~180–250 MiB | ~200–300 MiB | Single Uvicorn worker (`--workers 1`) |
| FFmpeg 1080x1920 Render + Audio Master | ~650–900 MiB (30 FPS preferred) | ~900–1400 MiB (60 FPS capable) | Serialized render queue + Resource Governor |
| Optional Local Foreground Matting (BiRefNet) | Disabled (insufficient headroom) | Admitted only when free RAM >= `2.6 GiB` | `PERSIANCRAFT_BIREFNET_MIN_FREE_RAM_GIB=2.6` |
| Minimum Free RAM Admission Floor | `400 MiB` | `400 MiB` | `PERSIANCRAFT_MIN_FREE_RAM_MIB=400` |
| Minimum Free Disk Admission Floor | `2.0 GiB` | `2.0 GiB` | `PERSIANCRAFT_MIN_FREE_DISK_GIB=2.0` |
| systemd Soft Memory Throttle (`MemoryHigh`) | `1.2G` api / `1.8G` render (operator override) | `1.2G` api / `2.6G` render | `deploy/persiancraft-api.service` & `deploy/persiancraft-render@.service` |
| systemd Hard Memory Ceiling (`MemoryMax`) | `1.6G` api / `2.2G` render (operator override) | `1.6G` api / `3.2G` render | `deploy/persiancraft-api.service` & `deploy/persiancraft-render@.service` (`OOMPolicy=stop`) |
| systemd Swap Cap (`MemorySwapMax`) | `256M` per unit | `256M` per unit | Prevents swap thrashing during video encode |

### Key Isolation Invariants
1. **Standalone Footprint**: All code, configs, SQLite WAL databases, CAS audio blocks, uploads, and backups live strictly inside `/opt/persiancraft/`.
2. **Zero Global MCP Pollution**: Optional ElevenLabs MCP discovery lives exclusively in `.agents/mcp_config.json.example` with a read-only `enabledTools` allowlist.
3. **Zero Re-Spend on Visual/Ad Changes**: Changing watermarks, sponsor banners, mid-roll ads, QR codes, or captions recompiles `CompositionGraphV1` and reuses cached `PCM 24kHz` AudioBlocks at **0 ElevenLabs credits**.
