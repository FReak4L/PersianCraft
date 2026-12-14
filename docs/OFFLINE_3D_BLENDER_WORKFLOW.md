# Offline GPU Workstation 3D Asset Lane (`EL4CTEO/rust-blender-mcp` -> CAS)

PersianCraft Studio supports photorealistic 3D product renders, turntables, and cutaway hero plates **without** installing Blender, Rust toolchains, or GPU drivers on the VPS and **without** violating dual-unit Zero-Trust isolation. All 3D rendering runs strictly on an offline/local GPU workstation and enters the studio exclusively as verified pre-rendered plates through `UserUploadMediaProvider` (`PluginKind.MEDIA`) and Content-Addressed Storage (`CAS`).

---

## 1. Zero-Trust Architecture Invariant (Why Offline-Only?)

PersianCraft targets a hardened **CPU-only 4–6 GiB VPS** with a strict dual-unit `systemd` boundary:

- **Isolated Offline Render Unit (`deploy/persiancraft-render@.service`):** Enforces `PrivateNetwork=yes`, 4 GiB safe defaults `MemoryMax=2.3G` (`MemoryHigh=1.9G`, `OOMPolicy=stop`; upgradeable via `6gb_studio` systemd drop-in to `MemoryMax=3.2G` / `MemoryHigh=2.6G`), `PrivateDevices=yes`, and zero credentials (`InaccessiblePaths=-/opt/persiancraft/.env`). The render unit has no outbound LAN, WAN, or Tailscale socket.
- **Credential-Holding API Unit (`deploy/persiancraft-api.service`):** Enforces 4 GiB safe defaults `MemoryMax=950M` (`MemoryHigh=700M`; `6gb_studio` drop-in `MemoryMax=1.6G`, combined 4 GiB ceiling `3.25G`) and `InaccessiblePaths=-/usr/bin/chromium -/usr/bin/chromium-browser -/usr/bin/google-chrome -/usr/bin/ffmpeg` so rendering processes never share memory with encrypted ElevenLabs/session secrets.
- **SSRF Guard (`persiancraft/core/security.py`):** `ssrf_safe_fetch` blocks loopback, link-local, RFC 1918 private LAN, and CGNAT/Tailscale addresses during runtime.

**Architectural Consequence:**
1. **Never** install Blender or run Cycles/EEVEE on the VPS.
2. **Never** open a live render-time RPC bridge from `persiancraft-render` to a workstation over LAN or Tailscale.
3. **Always** treat 3D output as immutable, hash-verified static/motion plates ingested into `assets/uploads/` (or a portable Brand Pack `.zip`) and referenced through the bundle `assets` allowlist.

---

## 2. Offline Airgap Architecture

```mermaid
flowchart LR
  subgraph WS["Offline Local GPU Workstation (Outside VPS)"]
    MCP["EL4CTEO/rust-blender-mcp (Apache-2.0, --exec guarded)"] --> BL["Blender 4.x / 5.x (Cycles / EEVEE, Rec. 709 bt709)"]
    BL --> PLATE["Pre-Rendered Plates (RGBA PNG / WebP / MP4)"]
  end

  subgraph GATE["Ingestion & Integrity Gate"]
    HASH["SHA-256 + TASL Provenance (<= 4096x4096, <= 25 MiB)"] --> UMP["UserUploadMediaProvider (PluginKind.MEDIA, path & ext guard)"]
    UMP --> CAS["assets/uploads/ & CAS (or Brand Pack .zip)"]
  end

  subgraph VPS["Hardened CPU VPS (persiancraft-render@.service)"]
    ALLOW["cdp_pipe.mjs assetAllowlist (/assets/<key> inside ASSETS_ROOT)"] --> SCENES["10 Pure-ESM Scenes (product_showcase / depth_cutout / comic_drama / photo_kenburns)"]
    SCENES --> FFM["PrivateNetwork=yes | MemoryMax=2.3G (3.2G 6gb drop-in) | Chrome CDP -> FFmpeg x264 MP4"]
  end

  PLATE -.->|"Manual / SCP / Brand Pack .zip (Zero Render-Time RPC)"| HASH
  CAS --> ALLOW
```

---

## 3. Recommended Tooling & Strict License Quarantine

Every dependency or external tool paired with PersianCraft must be commercially permissive (MIT / Apache-2.0). Never import, vendor, or copy code from copyleft or non-commercial repositories.

| Tool / Source | License | Status | Operational Role / Reason |
| :--- | :--- | :--- | :--- |
| **`EL4CTEO/rust-blender-mcp`** | **Apache-2.0** | **APPROVED** | Rust MCP control plane for local Blender 4.x/5.x GPU workstations; `--exec` guarded, atomic multi-op batching (up to 200 ops), zero GPL contamination. |
| **Blender 4.x / 5.x (Cycles / EEVEE)** | GPL-2.0+ *(standalone workstation app)* | **APPROVED (Offline Tool Only)** | Runs strictly as an external workstation renderer producing clean image/video plates (Blender output art is owned by the creator; never linked into PersianCraft). |
| `ahujasid/mcp-for-blender` | **GPL-3.0** | **QUARANTINED** | Copyleft license; **NEVER** import, vendor, or bundle. |
| `wrong-nebula/sculta` | **GPL-3.0** | **QUARANTINED** | Copyleft license; **NEVER** import, vendor, or bundle. |
| `ArcReel` | **AGPL-3.0** | **QUARANTINED** | Network copyleft; **NEVER** import, vendor, or bundle. |
| `bria-rmbg-2.0` | **Non-Commercial** | **QUARANTINED** | Explicitly blocked in `CommercialMattingProvider.BLOCKED_MATTING_MODELS`; use `modnet` (Apache-2.0) or `birefnet-general-lite` (MIT) instead. |
| `Ultralight-Digital-Human` | **Unlicensed (`license: null`)** | **QUARANTINED** | All rights reserved by default; **NEVER** import, vendor, or bundle. |

---

## 4. Exact Plate Render Contract

### 4.1 Container, Alpha, and Size Limits

`UserUploadMediaProvider` (`persiancraft/providers/media/adapters.py`) strictly allowlists `.png`, `.jpg`, `.jpeg`, `.webp`, `.svg`, `.mp4`, `.wav`, and `.mp3` (up to `50 MiB`), and rejects path traversal (`../`), absolute paths, backslashes, null bytes, URI schemes, and disallowed extensions (`.blend`, `.exe`, `.py`, `.sh`, `.webm`).

| Plate Type | Format & Pixel Spec | Max Dimensions / Size | Ingestion Target & Scene Compatibility |
| :--- | :--- | :--- | :--- |
| **Transparent Hero / Subject Cutout** *(Recommended)* | **`.png`** — RGBA 8-bit, **Straight Alpha**, sRGB / Rec. 709 (`bt709`) | `<= 4096x4096`, `<= 25 MiB` (`<= 10 MiB` in Brand Pack `.zip`) | `assets/uploads/` (`UserUploadMediaProvider` / `HeroArtMediaProvider`) -> `depth_cutout`, `product_showcase`, `comic_drama`, `photo_kenburns` via bundle `assets` allowlist. |
| **Compact Still Cutout / Backdrop** | **`.webp`** — RGBA 8-bit, **Straight Alpha**, sRGB / Rec. 709 (`bt709`) | `<= 4096x4096`, `<= 25 MiB` (`<= 10 MiB` in Brand Pack `.zip`) | `assets/uploads/` or Brand Pack `.zip` -> same still-plate scenes (`depth_cutout`, `product_showcase`, `comic_drama`, `photo_kenburns`). |
| **Motion / Turntable Plate** | **`.mp4`** — H.264 (`yuv420p`), Rec. 709 (`bt709`), 30 or 60 fps | `<= 3840x2160`, `<= 50 MiB` | `assets/uploads/` (`UserUploadMediaProvider`) or offline workstation NLE assembly. |
| **Alpha Motion Archive / NLE Plate** | **`.webm`** — VP9 + Alpha, Rec. 709 (`bt709`) | Workstation / NLE only | **Offline workstation NLE handoff only** (DaVinci Resolve / Premiere / Kdenlive). Transcode to RGBA `.png` stills or `.mp4` before `UserUploadMediaProvider` upload. |

> **Allowlist Wiring Note:** In `persiancraft/pipeline/runner.py`, declared `scene_props` media keys (`image_url`, `media_ref`, `asset_ref`) are rewritten to `/assets/<key>` only when present in the project's declared `assets` map, and `renderer/engine/cdp_pipe.mjs` serves them exclusively from `assetAllowlist` confined inside `PERSIANCRAFT_ASSETS_ROOT`. Undeclared or traversal paths are dropped or rejected.

### 4.2 Color Space & Alpha Checklist (Blender -> Chrome CDP -> FFmpeg)

- **Color Space (`bt709`):** Render with Blender Color Management set to **Display Device: `sRGB`** and **View Transform: `Standard`** or **`AgX`** baked into 8-bit sRGB/Rec. 709 (`bt709`) output. For `.mp4` plates, explicitly tag `-colorspace bt709 -color_primaries bt709 -color_trc bt709` so Chrome CDP and FFmpeg x264 match without gamma shift.
- **Straight vs. Premultiplied Alpha:**
  - Enable **Render Properties -> Film -> Transparent** (`scene.render.film_transparent = True`).
  - Export transparent `.png` plates with **Straight (Unassociated) Alpha** (`PNG` RGBA 8-bit in Blender writes straight alpha automatically). Browser DOM `<img>` / CSS `drop-shadow()` compositing in `depth_cutout` and `product_showcase` expects straight alpha; premultiplied alpha produces dark outline halos on soft edges.
  - Use opaque/premultiplied renders **only** when the 3D background is already flattened into the plate (for example, a full-bleed `photo_kenburns` or `comic_drama` panel).
- **Avoid Oversized Textures:** Cap plates to `<= 4096x4096` and `<= 25 MiB` (matches `MAX_IMAGE_DIMENSION = 4096` and `MAX_INPUT_IMAGE_BYTES = 25 MiB` in `persiancraft/workers/onnx_matting.py`). For `1080x1920` / `1920x1080` delivery, rendering subject plates at `1600–2160 px` on the long edge gives crisp supersampling while keeping Chromium decode RAM well under `MemoryMax=2.3G` (`3.2G` on `6gb_studio`).

### 4.3 Multi-Aspect Safe-Zone Framing (`config/safe_zones.json`)

Frame primary 3D subjects inside the active safe rectangle so platform chrome and RTL captions never occlude product geometry:

| Aspect Ratio | Canvas (`W x H`) | Safe-Zone Profile | Safe Area (`x, y, width x height`) | Framing Guidance |
| :--- | :--- | :--- | :--- | :--- |
| **`9:16`** | `1080x1920` | `universal` (`triple_safe`) | `60, 250, 840x1120` (`50, 380, 840x1040`) | Keep hero silhouette in upper/middle 60%; reserve `y >= 1370` for RTL captions & bottom chrome. |
| **`16:9`** | `1920x1080` | `youtube_16x9` / `aparat_16x9` | `96, 64, 1728x860` / `96, 72, 1728x848` | Place 3D object on left third (`x: 120..860`) so RTL Persian copy breathes cleanly on the right. |
| **`1:1`** | `1080x1080` | `square_1x1` | `54, 72, 972x880` | Center subject with `>= 8%` breathing margin around all four edges. |
| **`4:5`** | `1080x1350` | `instagram_feed_4x5` | `54, 90, 972x1110` | Ideal for `product_showcase`; anchor hero product above `y = 980` so spec callouts sit below. |

### 4.4 Mandatory Provenance (TASL) & SHA-256 Verification

Before copying a rendered plate into `assets/uploads/` (or bundling it into a Brand Pack `.zip` with `manifest.json` `sha256_manifest`), compute its SHA-256 digest and validate it against `UserUploadMediaProvider`:

```bash
# 1. Hash the offline Blender render on the workstation / staging host
sha256sum watch_hero_3d.png
# Example: 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08  watch_hero_3d.png

# 2. Copy verified plate into PersianCraft's assets root (never symlink outside ASSETS_ROOT)
install -m 0640 watch_hero_3d.png /var/lib/persiancraft/assets/uploads/watch_hero_3d.png

# 3. Verify path, extension, and size limits via UserUploadMediaProvider (0 credits)
.venv/bin/python -c '
from pathlib import Path
from persiancraft.providers.media.adapters import UserUploadMediaProvider

plate = Path("/var/lib/persiancraft/assets/uploads/watch_hero_3d.png")
res = UserUploadMediaProvider().validate_asset(
    "uploads/watch_hero_3d.png",
    {"size_bytes": plate.stat().st_size},
)
assert res["valid"], res["errors"]
print(res)
'
```

Always record TASL attribution (`title`, `author`, `source_url`, `license_id`, e.g., `CC0-1.0` or `CC-BY-4.0` for original studio 3D renders — never `NC` or `ND`) inside each beat's `tasl_attributions` field so the linter and export manifest maintain a full commercial audit trail.

---

## 5. End-to-End Ingestion Example (`VIDEO.md` + `persiancraft-mcp`)

### Step 1: Author `VIDEO.md` Referencing the Verified 3D Plate

```markdown
---
id: watch_3d_launch_fa
title: معرفی ساعت هوشمند سه‌بعدی
lang: fa
capsule: product_showcase
aspect_ratio: 4:5
style_pack_id: swiss_minimal_paper
format_profile: shorts
safe_zone_profile: instagram_feed_4x5
require_hero_approval: true
---

## Beat b01_hero [hook]
- scene_type: product_showcase
- duration_ms: 2800
- visual_mode: user_upload
- transition_in: wipe
- transition_ms: 240
- asset_refs: ["uploads/watch_hero_3d.png"]
- scene_props: {"image_url": "uploads/watch_hero_3d.png", "product_name": "ساعت سری ۴ پرو", "price_label": "۱۲,۹۰۰,۰۰۰ تومان", "badge": "رندر سه‌بعدی استودیو"}
- tasl_attributions: [{"title": "Watch Series 4 3D Hero Plate", "author": "Studio 3D Workstation", "source_url": "https://studio.example.invalid/assets/watch_hero_3d.png", "license_id": "CC0-1.0"}]
- display: طراحی تیتانیومی با شیشه یاقوت، آماده برای کار روزانه.
- tts: طراحی تیتانیومی با شیشه یاقوت، آماده برای کار روزانه.

## Beat b02_depth
- scene_type: depth_cutout
- duration_ms: 2800
- visual_mode: user_upload
- transition_in: crossfade
- transition_ms: 240
- asset_refs: ["uploads/watch_hero_3d.png"]
- scene_props: {"image_url": "uploads/watch_hero_3d.png", "headline": "دقت میلی‌متری"}
- tasl_attributions: [{"title": "Watch Series 4 3D Hero Plate", "author": "Studio 3D Workstation", "source_url": "https://studio.example.invalid/assets/watch_hero_3d.png", "license_id": "CC0-1.0"}]
- display: باتری چهارده‌روزه و مقاومت صددرصدی در برابر آب.
- tts: باتری چهارده‌روزه و مقاومت صددرصدی در برابر آب.
```

### Step 2: Run the Zero-Waste MCP Authoring & Export Loop (`persiancraft-mcp`)

1. **Create/Update Project (`0` credits):** Call `project_create_or_update(video_md=..., project_id="watch_3d_launch_fa")`.
2. **Deterministic QA Lint (`0` credits):** Call `project_lint(project_id="watch_3d_launch_fa")` to confirm RTL hygiene, TASL license compliance, and `4:5` safe-zone bounds.
3. **Hero Contact Sheet (`0` ElevenLabs credits):** Call `preview_contact_sheet(project_id="watch_3d_launch_fa", cols=3, rows=2)` to inspect the 3D plate alpha edges, drop-shadow contrast, and `depth_cutout` layering before spending a single TTS credit.
4. **Approve & Render:** Once the contact sheet passes visual review, call `approve_and_render(project_id="watch_3d_launch_fa", approve_hero=True, execute_render=True, expected_max_credits=500)` — optionally followed by `render_multi_aspect(project_id="watch_3d_launch_fa", aspect_ratios=["4:5", "9:16", "16:9", "1:1"])` which reuses Block-Level Audio CAS at **0 extra TTS credits** for aspects 2–4.
5. **Multi-Platform & Iranian Export:** Call `export_nle_and_platforms(project_id="watch_3d_launch_fa")` to return YouTube, Instagram, TikTok, **Aparat**, and **Telegram Channel** publish sheets, disclosure checklists, and a structured timeline summary.


---

## 6. External Plate Materializer & 3D-to-V2V Handoff (`plate_bridge.py` + `plate_mux.py`)

PersianCraft supports hybrid **3D-to-V2V** and **modular AI Video-Gen** plate materialization strictly **outside** the FastAPI API process (`persiancraft/api/` never invokes `ffmpeg`, `ffprobe`, or `run_media_qa()`).

### 6.1 Shared Rec. 709 Plate Normalizer (`persiancraft/providers/render/plate_mux.py`)

Both `scripts/blender_cutaway/render_cutaway_manifest.py` (PNG sequences -> MP4 via `mux_frames_to_mp4` with `-framerate` strictly before `-i`) and `persiancraft/providers/video_gen/plate_bridge.py` (AI video clips -> normalized silent plates via `normalize_video_plate`, **never** passing `-framerate` on video inputs) share one canonical Rec. 709 contract:

- **Color & Pixel Format:** `bt709` (`colorspace`, `color_primaries`, `color_trc`), TV range (`-color_range tv`), `yuv420p`, `setsar=1`.
- **Seek & Loop Hygiene:** Closed 0.5s GOP (`-g fps//2 -keyint_min fps//2 -sc_threshold 0 -x264-params open-gop=0:rc-lookahead=...`), `-movflags +faststart`, explicit `-an` (silent plate), and **never** `-use_editlist 0`.
- **Profile-Aware VPS Caps:** `4gb_safe` (`threads=2`, `rc-lookahead=20`, `veryfast`) and `6gb_studio` (`threads=3`, `rc-lookahead=30`, `faster`).
- **Anchors Envelope (`<shot_id>_anchors.json`):** Written atomically via `write_anchors_envelope()` with `"anchors"` strictly per-frame inside `"frames"` (`{"subject_id", "shot_id", "fps", "resolution", "frames": [{"frame", "time_s", "telemetry", "anchors": []}]}`), never top-level.

### 6.2 Hybrid Cost Routing & 3D-to-V2V Workflow

1. **Pre-Flight Zero-Credit Check (`0` credits):** Use `POST /api/v1/video-providers/probe` (`L0/L1/L2`) and `POST /api/v1/video-providers/quote-manifest` (`apply_routing_policy=true`) to verify credentials, check Video CAS (`assets/video_cas/`) hits, and confirm total `Audio + Uncached Video` credits stay within `video_max_credits_per_job` and `video_daily_credit_cap`.
2. **Hybrid 3-Beat AI Cap:** `config/video_providers.json` caps uncached paid AI beats at `max_ai_beats_per_project: 3` (`is_hook` -> `hero`/`climax` -> explicit). Video CAS hits cost `0` credits and do not consume the cap; all remaining beats route automatically to `blender_local` (`$0`, bypassing `CreditLedger` and `synthesis_kill_switch`).
3. **3D-to-V2V Conditioning Handoff:** Render structural hero geometry offline in headless Blender (`blender_local` -> Rec. 709 plate MP4), then optionally pass an HTTPS-hosted reference plate (`mode: "v2v"`, `conditioning: [{"role": "source_video", ...}]`) to a V2V-capable cloud video-gen provider (`higgsfield` or `runpod_comfy`; note that `runpod_comfy` also requires a valid single-batch `provider_params.workflow`) for stylistic enhancement while preserving exact 3D camera motion.
4. **Post-Normalization Silent-Plate QA:** Every materialized plate is verified via `run_silent_plate_qa()` (`has_audio is False`, `acodec is None`, duration tolerance `max(2/fps, 0.05s)`, `freeze_longest_s < min(1.5, 0.5*duration_s)` enforced as a **hard error**, `30s` subprocess timeout) and persisted alongside a tamper-evident `<shot_id>.qa.json` receipt. Every `paid_cloud` AI clip automatically records `youtube_contains_synthetic_media=True` in `disclosure_records`.

### 6.3 Safe SQLite Rollback / Downgrade Procedure

Because `video_gen` reuses `SCHEMA_VERSION = 2` (`credit_ledger` rows prefixed `video_gen:*` + `job_steps` WAI intents), rolling back to an older PersianCraft release that predates `video_gen` requires draining and archiving video accounting **before** the older binary opens the SQLite database:

1. **Drain & Reconcile Active Intents:** Stop all new `plate_bridge` submissions and keep the current release's API maintenance running until every abandoned or stale `RESERVED` `video_gen:*` row transitions to `UNKNOWN_OUTCOME` (note: `POST /api/v1/video-providers/reconcile-unknown` accepts `UNKNOWN_OUTCOME` and provisional `COMMITTED_FAIL_CLOSED` rows and returns HTTP `409` for `RESERVED`). Reconcile every `UNKNOWN_OUTCOME` row via `POST /api/v1/video-providers/reconcile-unknown`, then verify zero unresolved rows remain (`SELECT COUNT(*) FROM credit_ledger WHERE provider LIKE 'video_gen:%' AND status IN ('RESERVED','UNKNOWN_OUTCOME');` == `0`) before copying the database.
2. **Backup & Isolate Video Ledger Rows:** Back up the configured absolute database path (default `<repo>/data/persiancraft.db`, resolved from `Settings.resolved_db_path()`, **not** a relative `persiancraft.db` filename): `sqlite3 /abs/path/to/data/persiancraft.db ".backup /abs/path/to/backup_pre_downgrade.db"`. Verify the backup contains the expected `credit_ledger` (`provider LIKE 'video_gen:%'`) and `job_steps` (`stage = 'video_gen_intent'`) rows before exporting and pruning those archived rows from the downgraded DB copy so settled `video_gen:*` history cannot count against legacy audio/LLM credit caps on older releases.
