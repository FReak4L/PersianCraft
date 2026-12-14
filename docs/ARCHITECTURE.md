# PersianCraft Studio — System Architecture (`v2.2.0`)

**Version 2.2.0** · HADS-Aligned Technical Specification · Canonical Architecture Reference

## AI Manifest

- **Read `[SPEC]` blocks** for authoritative runtime contracts, state machines, plugin protocols, render pipelines, and storage guarantees.
- **Read `[BUG]` blocks** for historically verified pitfalls and locked guardrails before modifying core subsystems.
- **Companion diagram doc:** See [`docs/c4/c4-architecture.md`](c4/c4-architecture.md) for C4 Level 1–3 diagrams and [`docs/adr/`](adr/ADR-001-dual-elevenlabs-protocol.md) for decision rationale.

---

## 1. Architectural Design Principles

**[SPEC]**
- **CPU-Only 4–6 GiB VPS Envelope:** Idle control plane `< 70 MiB` RAM; peak render bounded via dual-unit cgroup v2 (`4gb_safe` default: API `950M`, Render `2.3G`; `6gb_studio` drop-in: API `1.6G`, Render `3.2G`).
- **Lean Zero-Bloat Core:** Strictly `7` core runtime Python packages (`fastapi`, `uvicorn`, `pydantic`, `pydantic-settings`, `httpx`, `argon2-cffi`, `defusedxml`) and `0` npm runtime dependencies. Optional extras (`dev`, `mcp`, `cutaway`, `nlp-onnx`) stay lazy-imported (`0 MiB` RAM / `0 ms` CPU when disabled).
- **Subject-Agnostic Engine:** `persiancraft/` and `scripts/blender_cutaway/` contain zero hardcoded topic assets; all subject material lives under `projects/<slug>/` or verified upload/CAS directories.
- **Fail-Closed Spend & Security:** Every paid cloud call (TTS or VideoGen) passes kill-switch + SQLite WAL `BEGIN IMMEDIATE` reservation BEFORE network I/O. Every external fetch pins DNS off-loop and disables redirects (`follow_redirects=False`).

---

## 2. End-to-End Pipeline & Dual-Track Dataflow

**[SPEC]**
```mermaid
flowchart TD
    IN["VIDEO.md / 6 Genre Capsules / Web Studio / 11-Tool MCP / REST API"] --> DIR["Director (MarkdownVideoDirector / Interactive / Manual) -> ProjectSpecV1"]
    DIR --> NLP["Persian NLP & Tones (persian.py, persian_tones.py, persian_nlp/adapters.py)"]
    NLP --> LINT["ProjectLinter (17 Config Rules / 23 Canonical Rule IDs)"]
    LINT --> HERO["BEFORE_TTS_SPEND 1-Hero-Shot Gate (3x2 Contact Sheet, 0 Credits)"]
    HERO -->|"SQLite BEGIN IMMEDIATE digest approval"| VOICE["Voice & Audio CAS (ElevenLabs v4/v4_turbo, Piper, TinyAva, HumanMic)"]
    VOICE --> ALIGN["Aligners & Crosswalk (Native TS, FasterWhisper+stable-ts, MMS Q8 ONNX, Silero VAD)"]
    ALIGN --> MEDIA["Media, VideoGen Router & Matting (5 VideoGen Providers, Video CAS, Iconify+resvg, ONNX Matting)"]
    MEDIA --> COMP["CompositionGraphV1 (9 Safe-Zone Profiles, 11 OverlayLayerTypes, BrandKit, AdCampaign)"]
    COMP --> RENDER["3 Render Paths: Zero-Chrome video_plate+ASS | Chrome CDP (10 ESM Scenes) | Opt-in Skia pictex_pill"]
    RENDER --> MASTER["FfmpegTwoPassAudioMaster (-14 LUFS, TP=-1.5, Stereo, SfxVault FTS5 + sfx_bus Ducking)"]
    MASTER --> QA["Gate 4 Media QA -> Tamper-Evident SHA-256 qa_receipt.json (video_ready: true)"]
    QA --> EXP["MultiPlatformExportProvider (YT Shorts/16:9, Reels, TikTok, Aparat, Telegram + C2PA/EU Art.50)"]
```

- **Dual-Track Separation (`BeatSpec`):**
  - `display_text`: Visual RTL Persian captions (standard digits, SI units, ZWNJ, zero audio tags).
  - `tts_text`: Spoken track (verbalized numbers/dates via `ParsiNormTtsVerbalizer`, explicit kasra/ezafe markers, up to 2 ElevenLabs audio tags like `[excited]`).
  - `build_token_crosswalk()` maps 1-to-N verbalized spans back onto canonical `display_text` words to produce monotonic `WordTimelineV1`.

---

## 3. 14-State `JobStage` Finite State Machine

**[SPEC]**
Defined in `persiancraft/core/domain.py` (`JobStage`):

```text
DRAFT -> PREVIEW_LOCAL -> SCRIPT_LOCKED -> BUDGET_RESERVED -> CALLING_CLOUD
      -> (CAS_HIT | CAS_COMMITTED) -> ALIGNED -> MEDIA_READY
      -> RENDERED -> MASTERED -> QA_PASS -> EXPORTED
      (any stage -> FAILED on unrecoverable error)
```

- `DRAFT`-only transformations (such as `proofread_draft_beats_batched()` in `providers/director/adapters.py`) refuse execution once a project advances past `JobStage.DRAFT`.
- `rework_beat` surgically patches one beat while keeping untouched `AudioBlockSpec` CAS hashes valid (`CAS_HIT` on unchanged beats; only modified beats re-synthesize).

---

## 4. Nine-Contract Plugin Kernel & Eight-Event `HookBus`

**[SPEC]**
`PluginRegistry` (`persiancraft/core/plugins.py`) manages **9 `@runtime_checkable` `Protocol` contracts** (`PluginKind`), loaded deterministically by `providers/builtin.py` and overridable via `config/plugins.json`:

| # | `PluginKind` | Built-in Plugin IDs (27 total) | Primary Responsibility |
|---|---|---|---|
| 1 | `director` | `interactive_handoff`, `manual_editor`, `markdown_video_director` | Script authoring, `VIDEO.md` lossless round-trip, hook variants |
| 2 | `voice` | `elevenlabs_rest`, `gemini_2_5_flash_tts`, `human_deepfilter`, `piper_farsi`, `tiny_ava_v2` | Credit estimation, cloud/local Persian TTS, mic denoising |
| 3 | `aligner` | `elevenlabs_native_ts`, `faster_whisper_stable_ts`, `mms_q8_onnx` | Dual-track `token_crosswalk` -> `WordTimelineV1` |
| 4 | `media` | `hero_art`, `real_photo_tasl`, `commercial_matting`, `vector_motion`, `user_upload`, `blender_local`, `wavespeed`, `fal`, `higgsfield`, `runpod_comfy` | Fail-closed asset ingestion, TASL checks, ONNX matting, Iconify/resvg, VideoGen plates |
| 5 | `overlay` | `builtin_overlay`, `sponsor_ad_overlay` | 11 `OverlayLayerType` descriptors (`watermark`, `sponsor_banner`, `midroll_ad`, `preroll_ad`, `cta_endcard`, `qr_promo`, `lower_third`, `progress_bar`, `rtl_captions`, `safe_zone_mask`, `custom_html`) |
| 6 | `audio_master` | `ffmpeg_two_pass_master` | Broadcast stereo 2-pass `-14 LUFS`, `TP=-1.5`, BGM/ad sidechain ducking |
| 7 | `render` | `chrome158_cdp_ffmpeg` | Chrome CDP stage, zero-Chrome `video_plate`, `pictex_pill`, Rec. 709 libx264 |
| 8 | `qa_critic` | `deterministic_qa_critic` | Deterministic pre-render safe-zone, WCAG contrast, RTL, TASL & disclosure critic |
| 9 | `export` | `multi_platform_export` | Multi-platform publish sheets (YouTube, Reels, TikTok, Aparat, Telegram) & timeline summary |

**`HookBus` (`persiancraft/core/hooks.py`) — 8 Priority-Ordered Async Lifecycle Events:**
1. `before_script_lock`
2. `before_tts_spend` (enforces 1-Hero-Shot Approval Gate when enabled)
3. `after_audio_commit`
4. `before_compose_layers`
5. `after_compose_layers`
6. `before_render`
7. `after_render`
8. `before_export`

---

## 5. Three Render Pipelines & Hybrid Assembly

**[SPEC]**
Implemented across `persiancraft/providers/render/` (`cdp_ffmpeg.py`, `ass_captions.py`, `pictex_pill.py`, `ffmpeg_spec.py`, `plate_mux.py`) and `renderer/`:

1. **Zero-Chrome `video_plate` + libass ASS (Primary Low-RAM Path):**
   - Validates all beats/plates via `validate_video_plate_beats()`.
   - Renders RTL Persian captions, `CalloutRTL`, configurable `BackPlate`, `bold_outline` + bottom gradient scrim, and assetless disclosure/sponsor/watermark pills via `libass` (`shaping=complex`) in a single Rec. 709 (`bt709`) FFmpeg pass — `0` Chromium processes.
2. **Unified Chrome CDP Stage (`cdp_transparent`):**
   - `renderer/engine/cdp_pipe.mjs` drives Headless Chromium (`__PERSIANCRAFT_SEEK__`) across **10 pure-ESM scene plugins** (`renderer/scenes/*.mjs`) + `spring.mjs` / `eye_fsm.mjs` / `ik2bone.mjs` + `captions_rtl.css` + `overlays.js`, streaming PNG/RGBA frames over `pipe:0` into FFmpeg.
   - Strips FFmpeg-owned watermark/image layers and system captions from `composition_graph.layers`, `graph.layers`, `layers`, and `overlay_descriptors` before launching the browser HUD to prevent double rendering.
3. **Opt-In Skia Pill Caption Pipe (`caption_renderer="pictex_pill"`):**
   - Path A reuses the already-locked optional `cutaway` extra (`skia-python>=144.1`, strictly lazy `import skia`).
   - Renders deduplicated tight-cropped caption-band RGBA PNGs strictly inside `safe_area` and streams them over a single deadline-enforced daemon writer thread into FFmpeg `image2pipe` (`overlay=x:y:shortest=1`), while keeping an overlay-only ASS pass (`include_captions=False`) for disclosures, watermarks, badges, and beat callouts.
4. **Hybrid Pattern A/B & Direct-Seek Contact Sheets (`ffmpeg_spec.py`, `plate_mux.py`):**
   - Closed-GOP (`0.5s`) H.264 stream-copy hook splicing (`build_hybrid_concat_copy_cmd`) and crossfade assembly (`build_hybrid_xfade_cmd`).
   - Direct-seek contact sheets (`build_direct_seek_contact_sheet_cmd`) and midpoint beat sampling (`compute_beat_midpoint_timestamps`).

---

## 6. Dual Content-Addressable Storage & SQLite WAL Ledger

**[SPEC]**
- **Block-Level Audio CAS (`persiancraft/core/cas.py`):**
  - Stores PCM 24 kHz / lossless FLAC + alignment JSON keyed by SHA-256 of normalized block text, voice, model, and seed.
  - Block 0 (`is_hook_block=True`) is hashed independently from body blocks so Hook A/B tests and `rework_beat` achieve `CAS_HIT` on unchanged blocks, and 1 voice synthesis serves all 4 aspect ratios (`9:16`, `16:9`, `1:1`, `4:5`) at `0` extra TTS credits.
  - Concurrency: permanent `<cas_dir>/.cas.lock` (`LOCK_SH` for reads/writes, `LOCK_EX` for `gc_unreferenced`) acquired BEFORE `db.transaction()`, with `os.fsync(dir_fd)` after atomic `os.replace()`.
- **Normalized Video CAS (`persiancraft/providers/video_gen/cas.py`):**
  - Deduplicates generated video plates by canonical request + byte-hashed `CharacterSheetSpec` reference images, enforced under `PERSIANCRAFT_VIDEO_CAS_MAX_TOTAL_BYTES` (`2 GiB` default).
- **SQLite WAL & 2-Phase Credit Ledger (`persiancraft/core/db.py`, `ledger.py`):**
  - Python 3.12+ `autocommit=True` connections with per-thread `RLock` (`_ThreadConnHolder`).
  - Spend partitioned strictly via `provider GLOB 'video_gen:*'` vs `NOT GLOB 'video_gen:*'`.
  - 2-phase reservation states: `RESERVED` -> `COMMITTED` | `RELEASED` | `UNKNOWN_OUTCOME` (fail-closed on `CancelledError` or transport drop after dispatch).

**[BUG] Never release a credit reservation after external dispatch starts**
- **Symptom:** Calling `ledger.release()` after `dispatch_started=True` (e.g., on `CancelledError` or timeout) allows silent budget overspend if the remote provider completed billing.
- **Fix:** Transition strictly to `UNKNOWN_OUTCOME` and reconcile via `reconcile_unknown_outcomes()` or `/api/v1/video-providers/reconcile-unknown`.

---

## 7. Repository Module Map

**[SPEC]**

| Path | Role |
|---|---|
| `persiancraft/core/` | Domain models (`domain.py`), SQLite WAL (`db.py`), Credit Ledger (`ledger.py`), Audio CAS (`cas.py`), Security/SSRF (`security.py`), Governor (`governor.py`), Themes (`themes.py`), Capsules (`capsules.py`), Brand Packs (`brand_pack.py`), Persian core (`persian.py`, `persian_tones.py`), Strict Input (`strict_input.py`), Container (`container.py`), Settings (`settings.py`), Observability (`observability.py`) |
| `persiancraft/compositor/` | `CompositionGraphBuilder` (`graph.py`), 17+23-rule `ProjectLinter` (`linter.py`), scene-content validators (`scene_content.py`) |
| `persiancraft/pipeline/` | Pipeline orchestrator (`runner.py`), Gate 4 Media QA & receipts (`media_qa.py`), split-worker preview queue (`preview_queue.py`) |
| `persiancraft/providers/` | 9 plugin domains (`director`, `voice`, `aligner`, `media`, `overlays`, `audio`, `render`, `qa`, `export`), `persian_nlp/`, and `video_gen/` (5 providers + router + bulkheads + CAS) |
| `persiancraft/api/` | FastAPI app factory (`app.py`), auth/CSRF/rate-limit deps (`deps.py`), error envelopes (`errors.py`), 9 routers (`routers/*.py`) |
| `persiancraft/workers/` | Isolated memory-bounded subprocess workers (`onnx_matting.py`, `mms_align.py`, `demucs_sep.py`) |
| `persiancraft/tools/` | Reference visual-style & cut-rhythm extractor (`taste_profiler.py`) |
| `persiancraft/web/` | RTL Mobbin-informed Web Studio SPA (`index.html`, `static/app.js`) |
| `persiancraft/cli.py` & `mcp_server.py` | Lazy-start 9-command CLI (`persiancraft`) and optional 11-tool FastMCP server (`persiancraft-mcp`) |
| `renderer/` | Zero-npm-dependency Node 22 ESM Chrome CDP engine (`engine/`) + 10 scenes (`scenes/`) + RTL CSS/overlays (`templates/`) |
| `scripts/blender_cutaway/` | Offline GPU workstation Blender 4.3–5.3 cutaway manifest & master scripts |
| `config/`, `migrations/`, `deploy/`, `evals/` | JSON policies/themes/capsules, SQLite up/undo migrations, hardened systemd/Caddy units, 22 deterministic Persian golden evals |
