# PersianCraft Studio — Security, QA Gates, Config & Operations (`v2.2.0`)

**Version 2.2.0** · HADS-Aligned Governance, Quality & Production Runbook

## AI Manifest

- **Purpose:** Canonical specification for all 17+23 `ProjectLinter` rules, Gate 4 Media QA & receipts, all 22 deterministic Persian golden evals, Zero-Trust security controls, all 38 `PERSIANCRAFT_*` environment variables, hardware profiles, and hardened production deployment.
- **Read `[SPEC]` blocks** for exact defaults, rule IDs, security boundaries, and verification commands.

---

## 1. Deterministic `ProjectLinter` (17 Config Rules / 23 Canonical Rule IDs)

**[SPEC]**
Defined in `config/linter_rules.json` and `persiancraft/compositor/linter.py`.

### 1.1 17 Active Config Rules (`config/linter_rules.json` `"rules"`)

| Config Rule ID | Severity | Key Parameters / Thresholds |
|---|---|---|
| `R01_BEAT_DURATION_BOUNDS` | `WARN` | `min_ms=1200`, `max_ms=4500`, `hard_max_ms=12000` |
| `R02_HOOK_DURATION_LIMIT` | `ERROR` | `require_first_beat_hook=True`, `max_hook_ms=3500` |
| `R03_TOTAL_DURATION_BAND` | `WARN` | `fast_viral` (`12000–45000 ms`), `deep_explainer` (`40000–90000 ms`) |
| `R04_DUAL_TRACK_PERSIAN_SANITY` | `ERROR` | `max_display_chars=180`, `max_tts_chars=360`, `forbid_audio_tags_in_display=True` |
| `R05_WORDS_PER_SECOND_PACING` | `WARN` | `min_wps=1.2`, `max_wps=4.8` |
| `R06_SAFE_ZONE_COMPLIANCE` | `ERROR` | `fail_on_strict=True`, `warn_on_warn_policy=True` |
| `R07_TASL_LICENSE_COMPLIANCE` | `ERROR` | Allowed: `CC0-1.0`, `CC-BY-4.0`, `CC-BY-3.0`, `Pexels`, `Pixabay`, `Unsplash`, `Public-Domain`; blocks `NC`, `ND`, `ALL-RIGHTS-RESERVED` |
| `R08_PAID_PROMOTION_DISCLOSURE` | `ERROR` | Requires `paid_product_placement` flag when active ad layer present |
| `R09_SYNTHETIC_MEDIA_DISCLOSURE` | `WARN` | Studio confirmation when synthetic media applicable |
| `R10_CAPTION_LINE_LENGTH` | `WARN` | `max_chars_per_line_fa=28`, `max_chars_per_line_en=34`, `max_lines=2` |
| `R11_THUMBNAIL_WCAG_CONTRAST` | `ERROR` | `min_ratio_normal=4.5`, `min_ratio_large=3.0` |
| `R12_AUDIO_LOUDNESS_AND_ATEMPO` | `WARN` | `target_lufs=-16.0..-12.0`, `atempo=0.9..1.2` |
| `R13_OVERLAY_CONCURRENCY_AND_OPACITY` | `WARN` | `max_concurrent_overlays=5`, `min_readable_opacity=0.35` |
| `R14_AUDIO_BLOCK_CREDIT_GUARD` | `ERROR` | `max_total_tts_chars=2500` |
| `R15_ALIGNMENT_TIMELINE_MONOTONICITY` | `ERROR` | `duration_tolerance=0.08` |
| `R17_CAPTION_READING_SPEED` | `WARN` | `max_cps_fa=17.0` |
| `R18_TONE_REGISTER_CONSISTENCY` | `WARN` | `strict_homograph_check=False` |

### 1.2 All 23 Canonical Rule IDs (`canonical_rule_ids`)

`R01_HOOK_DURATION`, `R02_MAX_BEAT_PAUSE`, `R03_TOTAL_DURATION_CAP`, `R04_ARABIC_CODEPOINTS`, `R05_CAPTION_AUDIO_TAGS`, `R06_BIDI_UNISOLATED`, `R07_LINE_LENGTH_OVERFLOW`, `R08_SAFE_ZONE_VIOLATION`, `R09_TASL_LICENSE_GUARD`, `R10_PAID_PROMOTION_DISCLOSURE`, `R11_SYNTHETIC_DISCLOSURE_GATE`, `R12_CHAR_BUDGET_CAP`, `R13_OVERLAY_Z_COLLISION`, `R14_PERSIAN_MODEL_SUPPORT`, `R15_LEGACY_VOICE_EXPIRY`, `R16_EMPTY_AFTER_TAG_STRIP`, `R17_CAPTION_READING_SPEED`, `R18_TONE_REGISTER_CONSISTENCY`, `R19_CONTINUITY_BIBLE`, `R20_SCENE_VARIETY_PACING`, `R21_AUDIO_TAG_LIMIT`, `R22_UNKNOWN_SCENE_OR_TONE`, `R23_SCENE_CONTENT_MISSING`.

---

## 2. Gate 4 Post-Render Media QA & Tamper-Evident Receipts

**[SPEC]**
Implemented in `persiancraft/pipeline/media_qa.py`:
- **Checks performed by `run_media_qa()`:** Resolution (`width x height`), FPS, codec (`h264`), pixel format (`yuv420p`), BT.709 color tags (`color_space`, `color_primaries`, `color_transfer`), duration tolerance, black-frame ratio & longest black/freeze duration (`measure_video`), EBU R128 loudness (`measure_loudness`, `-14 LUFS`, `TP <= -1.5`), audio silence/clipping (`measure_audio_qa`, `measure_audio_silence`), `caption_eof_overrun`, ASS/HUD safe-zone containment & bounding-box overlap (`evaluate_caption_hud_layout`), and opt-in `check_scene_pacing` (`measure_scene_pacing` via lazy `scenedetect`).
- **Silent Plate QA (`run_silent_plate_qa`):** Dedicated verification for pre-rendered VideoGen/Blender video plates (`build_silent_plate_expectations`).
- **Cryptographic Receipt (`write_receipt`, `verify_receipt`, `rebind_receipt_artifact`):**
  - Writes `qa_receipt.json` binding `verdict`, `artifact.sha256`, and `receipt_sha256`.
  - `verify_receipt()` rejects `UNVERIFIED`, `FAIL`, non-ASCII digests, tampered artifact bytes, oversized receipts (`> 256 KiB`), and non-regular files (`os.fstat` `S_ISREG`).
  - A render reports `video_ready: true` **only** when the MP4 exists on disk AND `media_qa_verdict == "PASS"`.

---

## 3. All 22 Deterministic Golden Evals (`evals/persian_golden_cases.json`)

**[SPEC]**
Run via `.venv/bin/python -m evals.harness --trials 3` (target: `22/22`, `pass^3 = 1.00`):

| Case ID | Verified Invariant |
|---|---|
| `case_01_colloquial_zwnj` | Colloquial ZWNJ preservation (`برمی‌گردم خونه‌مون`) |
| `case_02_dual_track_verbalization` | `$50` & `۱۴۰۵/۰۹/۲۱` verbalized in `tts_text` only; `display_text` untouched |
| `case_03_tone_register_consistency` | `conversational_tehrani` vs `newsreader_doc` register enforcement |
| `case_04_homograph_and_kasra` | Homograph detection & 100% explicit kasra (`ـِ`) preservation |
| `case_05_triple_safe_zone` | `triple_safe` safe-zone containment `(50, 380, 840, 1040)` |
| `case_06_r17_reading_speed` | `R17_CAPTION_READING_SPEED` (`<= 17` CPS gate) |
| `case_07_uts55_line_break_spoofing` | Unicode UTS #55 `U+2028`/`U+2029` line-break spoofing block |
| `case_08_ram_tiered_matting` | RAM-tiered ONNX matting (`modnet` on `4gb_safe`; `rmbg-2.0` gated `>= 3.5 GiB`) |
| `case_09_tiered_offline_aligners` | Tiered offline aligners (`mms_q8_onnx` subprocess + `faster_whisper_stable_ts` MIT) |
| `case_10_elevenlabs_legacy_voice_sunset` | ElevenLabs legacy Dec-31 voice sunset guard |
| `case_11_crosswalk_1_to_n_no_dup` | 1-to-N verbalized numbers emit 6 non-duplicated display `WordTiming` entries |
| `case_12_scribe_wer_cer_persian_norm` | Persian ASR WER/CER normalization (ZWNJ/digits = `0.0`; dropped words fail) |
| `case_13_atempo_timeline_sync` | `post_atempo=1.08` rescales `30000 ms` -> `27778 ms` within ITU-R BT.1359 (`+/-15 ms`) |
| `case_14_shekar_diacritic_protection` | Shekar mock preserves Kasra/Damma/Shadda/Tanwin & caps 4-mark Zalgo runs |
| `case_15_api_put_project_uts55_spoofing` | `PUT /api/v1/projects/{id}` rejects/strips UTS #55 line-break spoofing |
| `case_16_concurrent_credit_ledger_reserve` | 8-thread barrier race on `CreditLedger.reserve` -> `0` overspend (`BEGIN IMMEDIATE`) |
| `case_17_cancelled_error_credit_release` | Post-dispatch `CancelledError` propagates & marks row fail-closed `UNKNOWN_OUTCOME` |
| `case_18_offline_aligner_real_wav_file` | `FasterWhisperStableTsAligner` probes real 1.8s 16 kHz PCM16 WAV cleanly |
| `case_19_bold_outline_rtl_ass_no_backplate` | `cutaway_studio` `bold_outline` ASS (`BorderStyle=1/Outline=6/Shadow=3`, `{\blur0.8}`, unmirrored SI) |
| `case_20_broadcast_stereo_audio_master_chain` | `FfmpegTwoPassAudioMaster` (`TP=-1.5`, `-ac 2`, `loudnorm->aresample->alimiter->stereo`) |
| `case_21_gate4_tamper_and_unverified_export_block` | `verify_receipt` rejects `UNVERIFIED`, `FAIL`, tampered SHA-256 & non-ASCII digests |
| `case_22_c2pa_v21_eu_art50_and_youtube_rmw` | `DisclosureProfile` C2PA >= 2.1 + EU AI Act Art. 50 (2026-08-02) & non-mutating YouTube RMW |

---

## 4. Zero-Trust Security Controls (`persiancraft/core/security.py`)

**[SPEC]**
- **SSRF & DNS Pinning:** `ssrf_safe_fetch()` enforces HTTPS-only (`allowed_ports={443}`), blocks loopback/RFC1918/link-local/CGNAT/metadata IPs, disables redirects (`follow_redirects=False`), pins IPv4-first with IPv6 fallback + `sni_hostname` + `Host`, disables compressed response inflation (`Accept-Encoding: identity`), and uses a coalesced 8-worker `pc-dns` pool. `ArchivalCc0MediaSource` uses a separate isolated 2-worker `pc-archival-dns` pool shut down by `StudioContainer`.
- **Upload & Archive Defense:** Magic-byte MIME inspection (`validate_upload_bytes`), `defusedxml` SVG sanitization (`validate_svg_payload`), CWE-22 path confinement, CWE-59 symlink blocking, CWE-367 `dir_fd` handling in matting, and 7 zip-bomb/traversal guards in `brand_pack.py`.
- **Secrets & Redaction:** Precedence `$CREDENTIALS_DIRECTORY` (`systemd-creds`) > environment > `.env`; runtime secret registration + recursive `redact_value()` / `sanitize_exception_message()` across logs, HTTP errors, and `BaseExceptionGroup`.
- **Database Migrations (`migrations/`):** Versioned SQL up/undo pairs (`0002_disclosure_records.{up,undo}.sql`, `0003_ledger_and_job_indexes.{up,undo}.sql`).

---

## 5. Complete Environment Variable Reference (All 38 `Settings` Fields)

**[SPEC]**
Defined in `persiancraft/core/settings.py` (prefix `PERSIANCRAFT_`):

| Environment Variable | Type | Default | Purpose |
|---|---|---|---|
| `PERSIANCRAFT_APP_NAME` | `str` | `'PersianCraft Studio'` | Application display name |
| `PERSIANCRAFT_ENV` | `development\|production\|test` | `'development'` | Runtime mode |
| `PERSIANCRAFT_HOST` | `str` | `'127.0.0.1'` | API bind host (loopback recommended) |
| `PERSIANCRAFT_PORT` | `int` | `8765` | API bind port |
| `PERSIANCRAFT_BASE_DIR` | `Path` | repo root | Base workspace directory |
| `PERSIANCRAFT_CONFIG_DIR` | `Path \| None` | `None` (`base/config`) | Override JSON config directory |
| `PERSIANCRAFT_DATA_DIR` | `Path \| None` | `None` (`base/data`) | SQLite WAL DB & renders directory |
| `PERSIANCRAFT_ASSETS_DIR` | `Path \| None` | `None` (`base/assets`) | Media, Audio CAS & Video CAS root |
| `PERSIANCRAFT_BACKUPS_DIR` | `Path \| None` | `None` (`base/backups`) | SQLite backup destination |
| `PERSIANCRAFT_RUNTIME_PROFILE` | `4gb_safe\|6gb_studio` | `'6gb_studio'` | Hardware RAM/x264/matting profile |
| `PERSIANCRAFT_SPLIT_RENDER_WORKER` | `bool` | `False` | Delegate renders/previews to isolated worker unit |
| `PERSIANCRAFT_SESSION_SECRET` | `SecretStr` | auto/env | HMAC session signing key (`systemd-creds` supported) |
| `PERSIANCRAFT_ADMIN_USERNAME` | `str` | `'admin'` | Studio login username |
| `PERSIANCRAFT_ADMIN_PASSWORD_HASH` | `str` | `''` | Argon2id password hash |
| `PERSIANCRAFT_AUTH_DISABLED_IN_TESTS` | `bool` | `False` | Bypass auth strictly in test fixtures |
| `PERSIANCRAFT_TRUSTED_PROXY_CIDRS` | `tuple[str, ...]` | `()` | Trusted reverse-proxy CIDRs for `X-Real-IP` |
| `PERSIANCRAFT_MAX_HTTP_BODY_BYTES` | `int` | `16777216` (`16 MiB`) | Maximum HTTP request body size |
| `PERSIANCRAFT_ELEVENLABS_API_KEY` | `SecretStr \| None` | `None` | ElevenLabs REST API key (`systemd-creds` supported) |
| `PERSIANCRAFT_ELEVENLABS_OAUTH_TOKEN_PATH` | `Path \| None` | `None` | Optional OAuth token path |
| `PERSIANCRAFT_ELEVENLABS_BASE_URL` | `str` | `'https://api.elevenlabs.io'` | ElevenLabs API endpoint |
| `PERSIANCRAFT_FAL_API_KEY` | `SecretStr \| None` | `None` | Fal.ai VideoGen key (alias `FAL_KEY`) |
| `PERSIANCRAFT_WAVESPEED_API_KEY` | `SecretStr \| None` | `None` | Wavespeed.ai VideoGen key (alias `WAVESPEED_API_KEY`) |
| `PERSIANCRAFT_HIGGSFIELD_API_KEY` | `SecretStr \| None` | `None` | Higgsfield VideoGen key (alias `HIGGSFIELD_API_KEY`) |
| `PERSIANCRAFT_RUNPOD_COMFY_API_KEY` | `SecretStr \| None` | `None` | RunPod ComfyUI key (alias `RUNPOD_API_KEY`) |
| `PERSIANCRAFT_MAX_CHARS_PER_REQUEST` | `int` | `2500` | Single TTS request character cap |
| `PERSIANCRAFT_MAX_CREDITS_PER_JOB` | `int` | `5000` | Per-job TTS credit cap |
| `PERSIANCRAFT_DAILY_CREDIT_CAP` | `int` | `15000` | Daily global TTS credit cap |
| `PERSIANCRAFT_SYNTHESIS_KILL_SWITCH` | `bool` | `False` | Fail-closed emergency kill switch for cloud synthesis |
| `PERSIANCRAFT_VIDEO_BUDGET_ENABLED` | `bool` | `False` | Enable paid cloud VideoGen spend (off by default) |
| `PERSIANCRAFT_VIDEO_MAX_CREDITS_PER_JOB` | `int` | `25000` | Per-job VideoGen credit cap |
| `PERSIANCRAFT_VIDEO_DAILY_CREDIT_CAP` | `int` | `100000` | Daily global VideoGen credit cap |
| `PERSIANCRAFT_ALLOW_MANIFEST_CAP_OVERRIDE` | `bool` | `False` | Allow manifest-level budget cap override |
| `PERSIANCRAFT_MIN_FREE_DISK_GIB` | `float` | `2.0` | Resource Governor minimum free disk floor |
| `PERSIANCRAFT_MIN_FREE_RAM_MIB` | `int` | `400` | Resource Governor minimum free RAM floor |
| `PERSIANCRAFT_BIREFNET_MIN_FREE_RAM_GIB` | `float` | `2.6` | Free RAM floor to admit `birefnet-general-lite` |
| `PERSIANCRAFT_BRIA_MIN_FREE_RAM_GIB` | `float` | `3.5` | Free RAM floor for non-commercial `rmbg-2.0` gating |
| `PERSIANCRAFT_MAX_PSI_MEMORY_AVG10` | `float` | `20.0` | Linux PSI memory pressure stall ceiling (`avg10`) |
| `PERSIANCRAFT_VIDEO_CAS_MAX_TOTAL_BYTES` | `int` | `2147483648` (`2 GiB`) | Maximum disk quota for normalized Video CAS |
| `PERSIANCRAFT_UNRESTRICTED_LICENSES` | `bool` | `True` | Permit non-strict photo licenses when `True` |

*(MCP Streamable HTTP transport additionally reads `PERSIANCRAFT_MCP_TOKEN`; Chrome runner optionally honors `CHROME_PATH` / `PERSIANCRAFT_CHROME_BIN` / `PERSIANCRAFT_CHROME_NO_SANDBOX`.)*

---

## 6. Hardened Dual-Unit Production Deployment & Hardware Profiles

**[SPEC]**
- **Profiles (`config/runtime_profiles.json`):**
  - `4gb_safe`: `x264_threads=2`, `x264_rc_lookahead=20`, `birefnet_min_free_ram_gib=3.2`, matting=`modnet` (Apache-2.0), shipped `systemd` defaults (`API: MemoryHigh=700M / MemoryMax=950M`, `Render@: MemoryHigh=1.9G / MemoryMax=2.3G`).
  - `6gb_studio`: `x264_threads=3`, `x264_rc_lookahead=30`, `birefnet_min_free_ram_gib=2.6`, matting=`birefnet-general-lite` (MIT), drop-in overrides (`API: 1.2G/1.6G`, `Render@: 2.6G/3.2G`).
- **Deployment Artifacts (`deploy/`):**
  - [`deploy/persiancraft-api.service`](../deploy/persiancraft-api.service): Static `persiancraft-api` user, `InaccessiblePaths=-/opt/persiancraft/.env`, `LoadCredentialEncrypted`, blocks Chrome/FFmpeg.
  - [`deploy/persiancraft-render@.service`](../deploy/persiancraft-render@.service): Template unit (`%i`), static `persiancraft-render` user + shared `persiancraft-ipc` group, `PrivateNetwork=yes`, job-scoped `/queue/%i` bind mount, Chromium userns syscall allowlist.
  - [`deploy/Caddyfile.snippet`](../deploy/Caddyfile.snippet): TLS 1.3, 50 MB upload cap, strict CSP/HSTS/`nosniff`, loopback proxy to `127.0.0.1:8765`, `/metrics` blocked externally.
- **Directory Permissions:** `data/` `0700`, `assets/` `0750`, `queue/` `2770`, `backups/` `0700`.

---

## 7. Operational Troubleshooting Matrix

**[SPEC]**

| Symptom | Likely Cause | Resolution |
|---|---|---|
| `uv lock --check` fails after version bump | `pyproject.toml` updated without refreshing `uv.lock` | Run `uv lock` (without `--upgrade`) and verify `uv lock --check --python 3.12` |
| HTTP `412 hero_approval_required` on render | `require_hero_approval=True` active without digest-bound contact sheet | Run `preview_contact_sheet` -> inspect -> pass `approve_hero=true` + `contact_sheet_path` |
| `caption_renderer='pictex_pill'` fails to import | Optional `cutaway` extra (`skia-python>=144.1`) not installed | Install `uv sync --locked --extra cutaway` or use default `caption_renderer="ass"` |
| `persiancraft-mcp --transport streamable-http` refuses start | Non-loopback `--host` or missing `PERSIANCRAFT_MCP_TOKEN` | Bind strictly to `127.0.0.1` and export a 24+ byte `PERSIANCRAFT_MCP_TOKEN` |
| `ResourceGovernor` defers render / matting | Free RAM `< 400 MiB`, disk `< 2.0 GiB`, or PSI `avg10 > 20.0` | Check `/api/v1/system/resources`; switch to `4gb_safe` or free disk/RAM |
| `media_qa_failed` on live render | Loudness, BT.709 tags, black/freeze frames, or ASS/HUD safe-zone overlap | Inspect `qa_receipt.json` `failed_ids` and run `persiancraft verify-receipt <path>` |
