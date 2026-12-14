# PersianCraft Studio — Exhaustive Capabilities Catalog (`v2.2.0`)

**Version 2.2.0** · HADS-Aligned Feature Specification · Every Subsystem & Micro-Capability

## AI Manifest

- **Purpose:** Single exhaustive catalog of every built-in and opt-in capability in PersianCraft Studio `v2.2.0`, grounded directly in source code (`persiancraft/`, `renderer/`, `config/`, `scripts/`).
- **Read `[SPEC]` blocks** for exact module paths, class/function names, defaults, limits, and opt-in toggles.
- **Read `[NOTE]` blocks** for zero-overhead guarantees and intentional permanent exclusions.

---

## 1. Authoring, Director Plugins, Themes, Capsules & Characters

**[SPEC]**
- **3 Director Plugins (`persiancraft/providers/director/adapters.py`):**
  - `interactive_handoff` (priority `10`): Interactive prompt & JSON schema handoff with hook variants.
  - `manual_editor` (priority `20`): Direct JSON & beat-table editing.
  - `markdown_video_director` (priority `30`): Lossless `VIDEO.md` Markdown frontmatter + `## Beat` parser/dumper round-tripping canonical `ProjectSpecV1` with zero PyYAML dependency.
- **6 Declarative Genre Capsules (`config/genre_capsules/*.json`, `persiancraft/core/capsules.py`):**
  - `persian_explainer` (`blueprint_puppet`, `9:16`)
  - `cutaway_explainer` (`cutaway_studio`, `9:16`)
  - `finance_data` (`fintech_terminal`, `16:9`)
  - `editorial_news` (`editorial_noir_gold`, `9:16`)
  - `comic_story` (`manhwa_ink_comic`, `9:16`)
  - `product_showcase` (`swiss_minimal_paper`, `4:5`)
  - All 6 enable `require_hero_approval=True` by default.
- **9 W3C DTCG v2.0 Style Packs (`config/style_packs/*.json`, `persiancraft/core/themes.py`):**
  - `blueprint_puppet`, `cutaway`, `cutaway_studio`, `editorial_noir_gold`, `fintech_terminal`, `manhwa_ink_comic`, `retro_desk`, `swiss_minimal_paper`, `terminal_obsidian`.
  - Auto-upcasts v1.0 theme packs into sanitized `--sc-*` CSS custom properties with strict CSS-injection guards.
- **Character Continuity (`CharacterSheetSpec`, `resolve_character_sheets_for_shot`):**
  - Declare reusable `@character` references in `ProjectSpecV1` (`CharacterSheetSpec`) with reference image paths validated against `assets_root`; `plate_bridge.py` expands `@character` tokens into prompts and hashes reference image bytes directly into Video CAS keys for deterministic visual identity.
- **Opt-In Pre-TTS Batched LLM Subtitle Proofreader (`proofread_draft_beats_batched`):**
  - Strictly opt-in (`enabled=False` default) and `JobStage.DRAFT`-only (rejects locked/rendered specs).
  - Batches beats to a caller-supplied async LLM function, validates omission-preserving output via `BeatSpec.model_validate`, blocks UTS #55 spoofing via `reject_line_break_spoofing()`, and normalizes via `_repair_beat_text()`.

---

## 2. Persian NLP, Typography, Tone Presets & Optional ONNX Ezafe

**[SPEC]**
- **Core Persian Orthography & BiDi (`persiancraft/core/persian.py`):**
  - `normalize_persian()`: Normalizes Arabic Yeh/Kaf (`ي/ك`) AND 4 Kurdish/Urdu look-alikes (`ە/ھ/ہ/ې`) into canonical Persian forms, applies closed-class ZWNJ insertion (e.g. `می‌`, `نمی‌`, `‌ها`), protects explicit diacritics (kasra/damma/shadda/tanwin), and caps Zalgo diacritic runs.
  - `bind_persian_orphans()`, `wrap_rtl_caption_lines()`, `split_persian_caption_lines()`, `visible_persian_len()`: Prevents orphan prepositions/compound verbs from breaking awkwardly across caption lines.
  - `isolate_bidi_html()`, `isolate_bidi_unicode()`, `has_mixed_bidi()`: Wraps embedded LTR tokens, SI units, numbers, and symbols with Unicode FSI/PDI or HTML `<bdi>` isolation so numbers/units never mirror in RTL.
  - `build_token_crosswalk()`, `strip_audio_tags()`, `has_audio_tags()`, `estimate_persian_duration_ms()`: Maps 1-to-N verbalized spoken tokens back to visual `display_text` without duplicating words.
- **Advanced NLP Adapters (`persiancraft/providers/persian_nlp/adapters.py`):**
  - `ShekarNormalizerAdapter`: Optional Shekar bridge with explicit kasra/damma/shadda/tanwin protection and Zalgo capping.
  - `ParsiNormTtsVerbalizer`, `persian_int_to_words()`, `persian_number_to_words()`: Converts currency (`$50`), Jalali dates (`۱۴۰۵/۰۹/۲۱`), percentages, and numbers strictly in `tts_text` while leaving `display_text` untouched.
  - `PersianG2pTinyAdapter`: HomoRich homograph detector, explicit kasra verifier, and `predict_ezafe_candidates()` with optional local ONNX Ezafe inference (`ezafe_onnx_path=...`, `use_onnx=True`, extra `nlp-onnx`) and deterministic pure-Python fallback.
  - `PersianTextPipeline` & `compute_persian_wer()`: End-to-end dual-track text prep + ZWNJ/digit-normalized Persian WER/CER computation.
- **5 Calibrated Persian Tone Presets (`persiancraft/core/persian_tones.py`):**
  - `conversational_tehrani`, `fast_viral_explainer`, `suspense_dramatic`, `sarcastic_genz`, `newsreader_doc`.
  - Functions: `apply_tone_to_audio_config()`, `check_tone_register_consistency()`, `extract_register_markers()`, `shape_hook_cadence()`, `shape_persian_prosody()`, `estimate_tone_duration_ms()`.

---

## 3. Voice / TTS, Aligners, SFX Vault & Broadcast Audio Mastering

**[SPEC]**
- **5 Voice Providers (`persiancraft/providers/voice/`):**
  - `elevenlabs_rest` (priority `10`, network): Primary REST synthesis (`eleven_v4_turbo` / `eleven_v4` hybrid routing, PCM 24 kHz + `with_timestamps`, SFX v3, pronunciation dictionary sync, history recovery, legacy Dec-31 voice sunset guard).
  - `gemini_2_5_flash_tts` (priority `25`, opt-in disabled by default): Cloud backup TTS.
  - `human_deepfilter` (priority `30`, offline): Creator microphone ingestion + `DeepFilterNet3` denoising (`0` credits).
  - `piper_farsi` (priority `45`, opt-in disabled by default, offline): Commercial-safe local Piper ONNX Farsi TTS (`PiperFarsiProvider`, evictable `240 MB` budget, `0` credits).
  - `tiny_ava_v2` (priority `50`, offline): Lightweight local Persian preview TTS (`TinyAvaPreviewProvider`, `0` credits).
- **3 Aligner Providers & Pre-Alignment Utilities (`persiancraft/providers/aligner/adapters.py`, `voice/local_fallbacks.py`, `workers/mms_align.py`):**
  - `elevenlabs_native_ts` (priority `10`, `16 MB`): Zero-overhead character-to-word alignment with tag stripping.
  - `faster_whisper_stable_ts` (priority `15`, `480 MB`, MIT): Commercial-safe INT8 CTranslate2 + `stable-ts` offline forced alignment on 16 kHz WAV.
  - `mms_q8_onnx` (priority `20`, `1150 MB`): Isolated subprocess INT8 ONNX CTC-Viterbi Persian aligner (`workers/mms_align.py`).
  - `SileroVadSegmenter` & `trim_silence_edges_binary_search()` + pre-alignment FFmpeg `silenceremove` edge trimming.
  - `workers/demucs_sep.py`: Isolated local vocal/stem separation worker.
- **SQLite FTS5 CC0 SFX Vault & Stereo SFX Bus (`persiancraft/providers/audio/sfx_vault.py`, `sfx_bus.py`):**
  - `SfxVault`: Local SQLite FTS5 full-text search index over CC0 sound effects (`sanitize_fts5_query()`, `validate_audio_asset_id()`).
  - `mix_sfx_bus()`: Equal-power stereo panning (`compute_stereo_pan_gains()`), float32 stereo WAV rendering (`write_float32_stereo_wav()`), and governor-managed LRU decode cache (`register_sfx_cache_with_governor()`, `clear_sfx_decode_cache()`).
- **Broadcast 2-Pass Stereo Audio Master (`persiancraft/providers/audio/master.py`):**
  - `FfmpegTwoPassAudioMaster`: Highpass 80 Hz -> presence EQ -> `acompressor` -> stereo BGM/ad-slot `sidechaincompress` ducking -> 2-pass EBU R128 `loudnorm` (`-14.0 LUFS`, `TP=-1.5 dBTP`, `-ac 2`, `48 kHz`) -> `aresample` -> `alimiter`, plus `librubberband` formant-preserving `post_atempo` with automatic `WordTimelineV1` ITU-R BT.1359 (`+/-15 ms`) rescaling (`resolve_effective_post_atempo()`).

---

## 4. VideoGen 5-Provider Cost-per-Second Router & FLUX Arbitrage

**[SPEC]**
Implemented in `persiancraft/providers/video_gen/` (`router_policy.py`, `plate_bridge.py`, `cas.py`, `guard.py`, `resilience.py`, `providers/*.py`):

| Provider ID | Billing | Default Model | Pricing Reference | Supported Modes | Rate Limit |
|---|---|---|---|---|---|
| `blender_local` | `free_local` | `blender_4_5_cutaway` | `$0.00/s` | `t2v`, `i2v`, `v2v` | `120/60s` |
| `wavespeed` | `paid_cloud` | `wavespeed-ai/wan-2.2/i2v-720p-ultra-fast` | `$0.02/s` (`wan-2.2`), `$0.025/s` (`wan-2.6-flash`), `$0.003` FLUX Schnell keyframe | `t2v`, `i2v` | `30/60s` |
| `fal` | `paid_cloud` | `fal-ai/kling-video/v2.5-turbo/standard/image-to-video` | `$0.042/s` (`kling v2.5`), `$0.07/s` (`kling v2.6 pro`), `$0.003` FLUX Schnell keyframe | `t2v`, `i2v`, `flf2v` | `30/60s` |
| `higgsfield` | `paid_cloud` | `higgsfield-dop-standard` | `$0.125` flat (`5s`) | `t2v`, `i2v`, `v2v` | `20/60s` |
| `runpod_comfy` | `paid_cloud` | `comfyui-wan22-l40s` | `$0.000525/gpu-s` (~24 gpu-s/vid-s, warm/batch gated) | `t2v`, `i2v`, `v2v`, `flf2v`, `extend` | `20/60s` |

- **Cost-per-Second Routing (`select_cheapest_qualifying_route`, `route_manifest_beats`):** Ranks qualifying providers by true USD/second (supporting FLUX Schnell `$0.003` keyframe + cheap I2V arbitrage over expensive T2V) and deduplicates identical beats via `deduplicate_beat_cas_keys()`.
- **Resilience & Budget Guards:** `VideoGenBulkheads` (per-provider concurrency caps), `SlidingWindowRateLimiter` (O(1) LRU TTL), `CircuitBreaker`, SSRF-pinned download guard (`guard.py`, `follow_redirects=False`), normalized plate FFmpeg ingestion (`plate_mux.py`), and `PERSIANCRAFT_VIDEO_BUDGET_ENABLED` (default `False`) fail-closed credit ledger isolation.

---

## 5. Visual Media, Offline Icons, ONNX Matting & Tier-2 Option #5 Opt-Ins

**[SPEC]**
- **Core Media Validators (`persiancraft/providers/media/adapters.py`):**
  - `HeroArtMediaProvider` (`.png`, `.webp`, `.svg`, `.jpg`, `.jpeg`).
  - `RealPhotoTaslProvider` (`.png`, `.jpg`, `.jpeg`, `.webp`, `.avif` + optional strict commercial TASL enforcement blocking NC/ND).
  - `UserUploadMediaProvider` (`.png`, `.jpg`, `.jpeg`, `.webp`, `.svg`, `.mp4`, `.wav`, `.mp3`, `<= 50 MB`, magic-byte MIME verification via `validate_upload_bytes()`).
  - `VectorMotionProvider`: Validates `.svg`/`.json`/`.css`, resolves local `@iconify/json` collections with alias-chain + flip/rotate transforms (`resolve_iconify_svg()`), sanitizes with `defusedxml`, and rasterizes offline to PNG via `resvg` (`rasterize_svg_to_png()`, `0` Chrome, `< 50 MiB` RSS).
- **Isolated Still-Only Commercial ONNX Matting (`persiancraft/providers/media/matting.py`, `workers/onnx_matting.py`):**
  - Strictly still/keyframe images (`<= 4096x4096`, `<= 25 MiB`), `enable_cpu_mem_arena=False`, CWE-367 `dir_fd` path safety, CAS caching by `(image_sha256, model_id)`.
  - `4gb_safe`: **`modnet`** (Apache-2.0); `6gb_studio`: **`birefnet-general-lite`** (MIT, admitted only above `PERSIANCRAFT_BIREFNET_MIN_FREE_RAM_GIB=2.6`). Non-commercial `bria-rmbg-2.0` explicitly blocked in commercial mode.
- **Tier-2 Option #5 Opt-In Micro-Upgrades (`0 MiB` RAM / `0 ms` CPU when disabled):**
  1. **Talking-Head Pre-Tightener (`pre_tighten_talking_head_video`):** Opt-in (`enabled=False`) external `auto-editor` CLI wrapper for raw creator talking-head inputs only (`0` PyPI deps, atomic temp replace, timeout/missing-binary fallback to original clip; never touches `audio/master.py`).
  2. **Pre-TTS Batched Proofreader (`proofread_draft_beats_batched`):** Opt-in `DRAFT`-only LLM subtitle proofreader (see Section 1).
  3. **Openverse & Wikimedia CC0 Archival Stills (`ArchivalCc0MediaSource`):** Opt-in (`enabled=False`) CC0/PDM search & download via `ssrf_safe_fetch` (`follow_redirects=False`), isolated 2-worker archival DNS pool (`_get_archival_dns_executor()` + `shutdown_archival_dns_executor()` wired into `StudioContainer`), strict image-only MIME allowlist, and automatic `TaslAttribution` generation.
  4. **Zero-Chrome ThorVG Lottie Sidecar (`ThorVgLottieSidecar`):** Opt-in (`enabled=False`) Lottie JSON validator (`<= 5 MiB`, required structural keys) + external `tvg-lottie2gif` / `thorvg` CLI renderer + FFmpeg overlay args (`shortest=0:eof_action=pass`), `0` Chrome RAM.
  5. **Opt-In Shot-Pacing Audit (`measure_scene_pacing` in `pipeline/media_qa.py`):** Enabled only via `MediaExpectations(check_scene_pacing=True)`. Measures `scene_count`, `cut_count`, `longest_shot_s`, and `cuts_per_minute` via lazy `scenedetect`, skipping gracefully (`PASS`) when `scenedetect` is not installed.

---

## 6. Rendering, 10 Pure-ESM Scenes, 4 Aspects, Captions & Offline 3D

**[SPEC]**
- **4 Aspect Ratios & 9 Safe-Zone Profiles (`config/safe_zones.json`):**
  - `9:16` (`1080x1920`): `universal`, `youtube_shorts`, `instagram_reels`, `tiktok`, `triple_safe`.
  - `16:9` (`1920x1080`): `youtube_16x9`, `aparat_16x9`.
  - `1:1` (`1080x1080`): `square_1x1`.
  - `4:5` (`1080x1350`): `instagram_feed_4x5`.
- **10 Pure-ESM Scene Plugins (`renderer/scenes/*.mjs`, `0` npm deps):**
  - `blueprint_puppet`, `kinetic_typo`, `photo_kenburns`, `split_compare`, `data_kpi_chart`, `whiteboard_stroke`, `depth_cutout`, `code_walkthrough`, `comic_drama`, `product_showcase`.
  - Driven deterministically via `__PERSIANCRAFT_SEEK__` with `spring.mjs` physics, `eye_fsm.mjs` blink FSM, and `ik2bone.mjs` 2-bone inverse kinematics.
- **RTL ASS & Opt-In Skia Pill Captions:**
  - `ass_captions.py`: Proper RTL BiDi word-order preservation (`wrap_rtl_bidi_line()`), `CalloutRTL` beat callouts, configurable `BackPlate`, `bold_outline` (`BorderStyle=1/Outline=6/Shadow=3`, leading `{\blur0.8}`, automatic bottom scrim), unmirrored SI unit spans, and assetless disclosure/sponsor/badge pill overlays.
  - `pictex_pill.py` (`caption_renderer="pictex_pill"`): Path A locked `skia-python>=144.1` (3-arg `ParagraphBuilder.make(style, fc, skia.Unicodes.ICU.Make())`), tight-cropped caption band clamped strictly inside `safe_area`, PNG deduplication cache, full plate `n_frames` budget padding, single `image2pipe` stdin stream with deadline-enforced daemon writer thread, and overlay-only ASS pass (`include_captions=False`) for non-caption disclosures/callouts.
- **Offline GPU 3D Blender Cutaway Lane (`scripts/blender_cutaway/`, [`docs/OFFLINE_3D_BLENDER_WORKFLOW.md`](OFFLINE_3D_BLENDER_WORKFLOW.md)):**
  - Zero Blender or Rust on VPS; renders RGBA/MP4 plates offline via Apache-2.0 `EL4CTEO/rust-blender-mcp` (Blender 4.3–5.3) and ingests into PersianCraft CAS / `UserUploadMediaProvider`.

---

## 7. Multi-Platform Export, Compliance, Brand Packs, Web Studio & Taste Profiler

**[SPEC]**
- **Multi-Platform Export (`MultiPlatformExportProvider` in `persiancraft/providers/export/adapters.py`):**
  - Generates publish sheets & disclosure checklists for `youtube_shorts`, `instagram_reels`, `tiktok`, `aparat`, and `telegram_channel` (1024-char ZWNJ-safe caption), plus structured timeline summary (`fps`, `width`, `height`, `beat_count`, `layer_count`).
  - Supports **C2PA >= 2.1** + **EU AI Act Art. 50 (2026-08-02)** `DisclosureProfile` and non-mutating YouTube status Read-Modify-Write metadata checks.
- **Zero-Trust Portable Brand Pack `.zip` (`persiancraft/core/brand_pack.py`):**
  - `export_brand_pack_zip()` / `import_brand_pack_zip()` guarded by 7 archive invariants: CWE-22 traversal block, CWE-59 symlink/special-file rejection, encrypted-entry rejection, 64-file cap, 10 MiB per-member & 32 MiB total cap, 50x zip-bomb ratio guard, and `defusedxml` SVG sanitization (Hypothesis-fuzzed).
- **Mobbin-Informed RTL Web Studio (`persiancraft/web/index.html`, `static/app.js`):**
  - Single-page RTL studio shell with visual style-pack picker, 4-aspect switcher + live safe-zone overlay simulator, dual-pane script/storyboard editor, Persian caption presets, Brand Kit drawer, and frame-preview scrubbing.
- **Reference Visual Taste Profiler (`persiancraft/tools/taste_profiler.py`):**
  - Extracts style packs from reference media (`extract_style_pack()`): CIELAB color-space conversion (`srgb_to_cielab()`), robust palette extraction (`compute_palette_median_mad()`), temporal motion/variance masks (`compute_temporal_variance_mask()`), and cut-rhythm analysis (`analyze_cut_rhythm()`).

**[NOTE] Intentionally Excluded / Permanently Removed Modules (Zero LOC)**
To protect VPS memory, licensing hygiene, and maintainability, the following are permanently absent and must never be re-added: `OpenTimelineExportProvider` (`.otio`/`.fcpxml`), `master.py:build_smart_pacing_filter`, `jenca.py`, `ava82m_tts.py`, `elevenlabs_{dubbing,mcp,music,qa_scribe}.py`, `PocketTtsFarsiProvider`, built-in Telegram Bot runtime, and Live SSE Pub/Sub broker.
