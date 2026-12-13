# Changelog

## [2.0.0](https://github.com/FReak4L/PersianCraft/compare/persiancraft-studio-v1.0.0...persiancraft-studio-v2.0.0) (2026-12-13)


### ⚠ BREAKING CHANGES

* **mcp:** approve_and_render now defaults to approve_hero=false and requires an existing contact_sheet_path inside the studio data dir when approving.

### Features

* **ecosystem:** suppress kinetic_typo duplicate captions, namespace beat overlays, lint hook_variants, expose schema/tiers ([#29](https://github.com/FReak4L/PersianCraft/issues/29)) ([588dcb4](https://github.com/FReak4L/PersianCraft/commit/588dcb4d563abe393d44ed5e48e8cae701072e62))
* **input:** forgiving-but-strict inputs for small models (did-you-mean, Persian repair, working tones) ([#25](https://github.com/FReak4L/PersianCraft/issues/25)) ([0bc8895](https://github.com/FReak4L/PersianCraft/commit/0bc889533d2917945ca82b6bd8a6b4c027c44496))
* **mcp:** agent-safe surface for any model tier (approval gate, video_ready, hints, AGENTS.md) ([#24](https://github.com/FReak4L/PersianCraft/issues/24)) ([2d22208](https://github.com/FReak4L/PersianCraft/commit/2d2220823eef5a4aa64d97cd9c9008373bfa5d94))
* **qa:** post-render media QA + tamper-evident QA receipt; video_ready needs PASS ([#26](https://github.com/FReak4L/PersianCraft/issues/26)) ([9a5c742](https://github.com/FReak4L/PersianCraft/commit/9a5c742d6ba4c3476e06919cc6d87853a3e3e63c))


### Bug Fixes

* **scenes:** never render template sample text; R23 + headline fallback + natural prop names ([#27](https://github.com/FReak4L/PersianCraft/issues/27)) ([739c0b8](https://github.com/FReak4L/PersianCraft/commit/739c0b8f630fc99c7008960697df0c6afe3cdeb5))

## [1.0.0](https://github.com/FReak4L/PersianCraft/compare/persiancraft-studio-v0.1.0...persiancraft-studio-v1.0.0) (2026-12-12)


### Features

* **aligner,media:** replace NC MMS with MIT faster-whisper and enforce commercial matting (modnet/birefnet-lite) ([22d8061](https://github.com/FReak4L/PersianCraft/commit/22d80610d9c636d36d7ee3a8ceb163129a71c2cf))
* **api,cli:** wire Persian tones/prepare routes, Music/Scribe estimators, and legacy voice guard ([9962f28](https://github.com/FReak4L/PersianCraft/commit/9962f287bc402a4009e4551683375cdc9d3b1571))
* **audio,tools:** add true 2-pass loudnorm, rubberband formant preservation, and CIELAB taste profiler ([b1809ef](https://github.com/FReak4L/PersianCraft/commit/b1809ef3be5d41f2c7a7876b956a4fbcd1334e2a))
* **compliance,db:** add YT containsSyntheticMedia, C2PA opt-in, EU Art. 50, and paired SQLite migrations ([0153137](https://github.com/FReak4L/PersianCraft/commit/0153137922f5c1e9172b804987992977d0b4c334))
* **compositor:** add Persian RTL engine, 5-source watermark/ad layer graph, and 16-rule QA linter ([e9c67d4](https://github.com/FReak4L/PersianCraft/commit/e9c67d4cffaae29ff88852c5d287c184fc35679b))
* **core:** add 9-contract plugin registry, HookBus, SQLite WAL, credit ledger, CAS, and security hardening ([03bcf16](https://github.com/FReak4L/PersianCraft/commit/03bcf16a45e01730211323625b3f9c0dac14d627))
* **elevenlabs:** add late-2026 REST v4, EffectsSpec, history recovery, Music v2.5, Scribe v3, and Dubbing v2 ([8b0c93f](https://github.com/FReak4L/PersianCraft/commit/8b0c93fd3a72aa9b10f80100c520c8c55f781828))
* **health,tests:** add deep /api/v1/health/ready probe and v0.5 Zero-Trust compliance tests ([5554e93](https://github.com/FReak4L/PersianCraft/commit/5554e93186df1590cfc723b60a3e5ec16d1f2fef))
* **persian:** add 5 tone presets, Shekar/G2P/ParsiNorm adapters, triple_safe, and ALREQ RTL CSS ([c614cc8](https://github.com/FReak4L/PersianCraft/commit/c614cc8a01dedff5af26c32be615f3fc99aa9820))
* **persian:** scientific Persian excellence, prosody/sync/RTL & ReDoS/DoS hardening (P1–P4) ([#16](https://github.com/FReak4L/PersianCraft/issues/16)) ([430831f](https://github.com/FReak4L/PersianCraft/commit/430831fc96d08f5df9d1dfad834ab04f4b2509a4))
* **providers:** add 20 hot-swappable plugins across all 9 contracts and JSON config plane ([972be5d](https://github.com/FReak4L/PersianCraft/commit/972be5de9463061e591db0ba98d2fb3d2da57edb))
* **security,deploy:** add dual-unit Zero-Trust systemd, DNS-pinned SSRF, UTS [#55](https://github.com/FReak4L/PersianCraft/issues/55), and FFmpeg whitelist ([cb66363](https://github.com/FReak4L/PersianCraft/commit/cb663636f864f699ee2ecf6e2ce1abbd3eda9870))
* **studio:** add modular pipeline runner, FastAPI control plane, SSE jobs, diskless renderer, and RTL admin shell ([6d592e2](https://github.com/FReak4L/PersianCraft/commit/6d592e2862d720b77e69337c50fbf1f3b092fbb3))
* **v0.2:** Wave 1 — Persian NLP/Tones/ALREQ Engine & Late-2026 ElevenLabs Suite ([8c2d246](https://github.com/FReak4L/PersianCraft/commit/8c2d246d1f75c9c81fa5831242042d3dce41cda9))
* **v0.4:** Wave 2 — Commercial-Safe Local Voice/Aligner/Matting, 2-Pass DSP & Taste Profiler ([9e1e959](https://github.com/FReak4L/PersianCraft/commit/9e1e959f89ad146d120b1d63b22b7b97c5e19551))
* **v0.5:** Wave 2 — Dual-Unit Zero-Trust systemd, DNS-Pinned SSRF, UTS [#55](https://github.com/FReak4L/PersianCraft/issues/55), & 2026 Compliance ([56e3640](https://github.com/FReak4L/PersianCraft/commit/56e364068e4ce60ab55154f2a377dc43f1a91420))
* **v2.0-wave1:** live MP4 render plumbing, multi-aspect, ThemePackV2 (8 niches), 6 ESM scenes & 3x2 contact sheets ([#19](https://github.com/FReak4L/PersianCraft/issues/19)) ([779d490](https://github.com/FReak4L/PersianCraft/commit/779d490376cfd2051c84b90712209d62303b6e2f))
* **v2.0-wave2:** VIDEO.md director, 5 Genre Capsules, 1-Hero-Shot TTS gate & optional 10-tool persiancraft-mcp ([#20](https://github.com/FReak4L/PersianCraft/issues/20)) ([2af673b](https://github.com/FReak4L/PersianCraft/commit/2af673b047c77bc3a7e54ca8f7bba40ad0946dc3))
* **v2.0-wave3:** zero-dep OTIO/FCPXML + Aparat/Telegram export, still-only ONNX depth cutout & Zero-Trust Brand Pack .zip ([#21](https://github.com/FReak4L/PersianCraft/issues/21)) ([035eba4](https://github.com/FReak4L/PersianCraft/commit/035eba47bcb300d7642c4a3a68c5e3fd0ee4e569))
* **v2.0-wave4:** Mobbin Studio v2.0 UX, 3 niche ESM scenes (10 total), offline 3D guide & v2.0 README ([#22](https://github.com/FReak4L/PersianCraft/issues/22)) ([0cc6577](https://github.com/FReak4L/PersianCraft/commit/0cc6577232060012deecab3dbfdc22d45bc34fb3))
* **v2.1:** zero-trust split-worker preview queue, opt-in unrestricted engines, FFmpeg smart pacing, R19/R20 continuity & 3-stage Persian caption splitter ([#23](https://github.com/FReak4L/PersianCraft/issues/23)) ([4605f7d](https://github.com/FReak4L/PersianCraft/commit/4605f7dd463bb0099acd364dd6e0699f8dc79f97))
* **voice:** upgrade tiny-ava/DeepFilterNet3/Silero-VAD/Ava-82M and add Gemini 2.5 Flash TTS ([d62007b](https://github.com/FReak4L/PersianCraft/commit/d62007b45747e571b087514f91aed742d02ec24a))
* **wave3:** structured observability, deterministic evals harness (pass^3), and real FFmpeg golden media QA ([#8](https://github.com/FReak4L/PersianCraft/issues/8)) ([f02b5ec](https://github.com/FReak4L/PersianCraft/commit/f02b5ec3a4943f35d94e07bd477fed674a35caee))


### Bug Fixes

* **audio,media,tools:** honor two_pass_lra & matting defaults, preserve variance precision, and fullmatch pack_id ([acc73f5](https://github.com/FReak4L/PersianCraft/commit/acc73f544295cf94c255f6debe66022f51db00a2))
* **ci:** install ffmpeg when absent on GitHub runner for Studio preview render ([#3](https://github.com/FReak4L/PersianCraft/issues/3)) ([be06653](https://github.com/FReak4L/PersianCraft/commit/be0665329ed831de5ef23a3c8365ee74750d5d6e))
* **compliance,tests:** separate YT paidProductPlacementDetails, enforce EU Art. 50 watermark, and add PR [#6](https://github.com/FReak4L/PersianCraft/issues/6) tests ([e492a0a](https://github.com/FReak4L/PersianCraft/commit/e492a0a4e7d75f7795db03ad4b4f306eda48f1a0))
* **deploy,health:** document state cutover, set PERSIANCRAFT_ASSETS_ROOT, and support split_render_worker readiness ([f151815](https://github.com/FReak4L/PersianCraft/commit/f1518150358ccf6ce774a5a59a593da2e76f7cc7))
* **elevenlabs:** align audio_effects/music_v2_5/dubbing_v2/history contracts, enforce HTTPS, and harden vault rollback ([3851ba6](https://github.com/FReak4L/PersianCraft/commit/3851ba6ff51946db8d049674664988f3f29bfe03))
* full CodeRabbit + Mira security, runtime, and contract hardening (197 tests, 0 CVEs) ([#4](https://github.com/FReak4L/PersianCraft/issues/4)) ([73d072f](https://github.com/FReak4L/PersianCraft/commit/73d072f247d26512a0bb356cd798c2427b5798e9))
* **persian:** count post-digit sentence periods and preserve ZWNJ placeholders during digit conversion ([a3859f9](https://github.com/FReak4L/PersianCraft/commit/a3859f981b0f680ac1a48d33fea1b46def4d928e))
* **security,renderer:** IDNA Host, off-loop DNS, gzip-bomb raw streaming, and JS FFmpeg whitelist/demuxer ([c94f4ac](https://github.com/FReak4L/PersianCraft/commit/c94f4ac59ae7a3a1c4648ae68935ccb51b39cd11))
* **v1.1-sprint1:** P0 critical leaks, security hardening, credit/CAS integrity, and renderer teardown ([#14](https://github.com/FReak4L/PersianCraft/issues/14)) ([a56f8a4](https://github.com/FReak4L/PersianCraft/commit/a56f8a4b8ecf7c8d4d0b417c0217f4182635bd96))
* **v1.1-sprint2:** Persian linguistics, W3C ALReq RTL typography, broadcast audio mastering, and aligner hardening ([#15](https://github.com/FReak4L/PersianCraft/issues/15)) ([d305ca6](https://github.com/FReak4L/PersianCraft/commit/d305ca6376dd6cc9e8563ae2d145fef35d72f13a))
* **voice,workers:** add ava82m_tts worker, Gemini synthesize() adapter, and transactional TinyAva load() ([84a3501](https://github.com/FReak4L/PersianCraft/commit/84a3501541c5406e7eb1cb3e77232bf38e04ab62))


### Performance Improvements

* **v1.1-sprint3:** SQLite thread-local reuse, async offload, parallel/stitched TTS & fast CDP JPEG pipe ([#17](https://github.com/FReak4L/PersianCraft/issues/17)) ([0db9a82](https://github.com/FReak4L/PersianCraft/commit/0db9a829186c1417c73a8753a68763669af1fdb2))


### Documentation

* **architecture:** add C4 diagrams, 6 ADRs, and hardened systemd/Caddy deploy specs ([4fac17d](https://github.com/FReak4L/PersianCraft/commit/4fac17d93dc15c3452e017a8a027177c2bc09549))
* **release:** update README for v1.0.0 and wire single-source version metadata ([#12](https://github.com/FReak4L/PersianCraft/issues/12)) ([4119be3](https://github.com/FReak4L/PersianCraft/commit/4119be390753ffe0d4566b0d23b353ea816c9996))


### Miscellaneous Chores

* **deps:** update github-actions ([#10](https://github.com/FReak4L/PersianCraft/issues/10)) ([0e2b467](https://github.com/FReak4L/PersianCraft/commit/0e2b467c1f9ed35a495f4f9fae332a627ba5878f))
