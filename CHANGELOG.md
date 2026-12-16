# Changelog

## [2.3.0](https://github.com/FReak4L/PersianCraft/compare/persiancraft-studio-v2.2.0...persiancraft-studio-v2.3.0) (2026-12-16)


### Features

* **renderer:** Phase 3 C3a — 3D/4D engine, stateless VFX, 16 Text FX, 12 Scene FX & audit hardening ([#65](https://github.com/FReak4L/PersianCraft/issues/65)) ([ea2efe6](https://github.com/FReak4L/PersianCraft/commit/ea2efe692cc8ebb2e06610592ab757a06eea3ffa))
* **v8-wave1:** zero-dep alignment, Gate 4 QA, Persian traps, Skia karaoke, 2D lip-sync & DSP ([#54](https://github.com/FReak4L/PersianCraft/issues/54)) ([5fb021a](https://github.com/FReak4L/PersianCraft/commit/5fb021a3109ebdcf63ccb5bff84a2dc4e78a18cf))
* **v8-wave2:** opt-in ONNX CPU reframe, real Ezafe, Piper Ceil, sherpa denoise, GigaAMVAD & hardsub shift ([#56](https://github.com/FReak4L/PersianCraft/issues/56)) ([9fcdfb7](https://github.com/FReak4L/PersianCraft/commit/9fcdfb7678e24090554db2a9a49ded58ea0725c9))
* **v8-wave3:** Pure-ESM security foundation & Persian Lip-Sync v2 facial acting ([#57](https://github.com/FReak4L/PersianCraft/issues/57)) ([e057abe](https://github.com/FReak4L/PersianCraft/commit/e057abec926ada91ac6b62581f540515187f6260))
* **v8-wave4:** Keyframe-First engine core, unified cinema camera, flexible cuts & 7 health fixes ([#58](https://github.com/FReak4L/PersianCraft/issues/58)) ([d1fe616](https://github.com/FReak4L/PersianCraft/commit/d1fe61689a95947d4479d4fe5d7775f8b7e0c229))
* **v8-wave5:** studio keyframed stickman engine, 3-plane environments & Phase 0 PR B.1 hardening ([#59](https://github.com/FReak4L/PersianCraft/issues/59)) ([955c0f0](https://github.com/FReak4L/PersianCraft/commit/955c0f05596aee7c3e9187bdaee1cbe5b832620d))
* **v9-phase1-c1a:** OFL font vault, 7 caption styles, unified camera/17 shots, 24 cuts, EntityRigInterface, 5-stage choreography & 3-tier pipeline ([#60](https://github.com/FReak4L/PersianCraft/issues/60)) ([b6b323d](https://github.com/FReak4L/PersianCraft/commit/b6b323d8fcff57d0a21e84d2aa223f5177a7eea2))
* **v9-phase1-c1b:** 18 studio environments, Oklab lighting rig, cached textures, CPU-safe D6/D5 DoF, 6 real-photo modes, overlays dirty diffing & governor/queue backpressure ([#61](https://github.com/FReak4L/PersianCraft/issues/61)) ([f129e78](https://github.com/FReak4L/PersianCraft/commit/f129e781fff78a4d1b3ad83f5a73bfa22f50d25e))
* **v9-phase2-c2a:** parametric muscle/wardrobe (84 pieces + 8 fabrics), 36 props, 24 hands, 6 IK gestures, 13x26 poses, 20 faces, 12 behaviors, 16 D4b auras & 3 Drop-In manifests ([#62](https://github.com/FReak4L/PersianCraft/issues/62)) ([b5a3028](https://github.com/FReak4L/PersianCraft/commit/b5a3028f2d9b7730b2bd6c59f2bafa8867aaab61))
* **v9-phase2-c2b:** 8 multi-actor formations, eye-line/180-axis, post-camera balloons, 12 placement modes, 48 offline foley synths & shorts playbook ([#64](https://github.com/FReak4L/PersianCraft/issues/64)) ([f224039](https://github.com/FReak4L/PersianCraft/commit/f2240397d0ed2d627f6db18730ec4686a57e9f36))
* **v9-phase3-c3b:** hierarchical keyframes v2, 16 acting macros, 14 3D poses, 8 3D stages, Posner eye-tracking & adaptive scdet ReelRemixer ([#66](https://github.com/FReak4L/PersianCraft/issues/66)) ([1963151](https://github.com/FReak4L/PersianCraft/commit/1963151ce4b8a429d63dd3576048b7a71a0d6fb9))


### Bug Fixes

* **v9-phase1:** align render_tier QA/hybrid/parity, wire photo_media sanitization & cap lighting keyframes ([#63](https://github.com/FReak4L/PersianCraft/issues/63)) ([0e25270](https://github.com/FReak4L/PersianCraft/commit/0e2527077c02923458831c96ec7803748e78ecec))

## [2.2.0](https://github.com/FReak4L/PersianCraft/compare/persiancraft-studio-v2.1.0...persiancraft-studio-v2.2.0) (2026-12-14)


### Features

* **ci-tests:** v6 Track D post-release uv.lock sync, dual branch CI gates, Schemathesis auth/CSRF, modular video_gen tests & evals 19-22 ([#41](https://github.com/FReak4L/PersianCraft/issues/41)) ([80d766d](https://github.com/FReak4L/PersianCraft/commit/80d766d1bd25b35df61177aa2aa04b6cab4864ce))
* **core-api-cli:** v7 Wave 2 DB WAL profiles, lossless FLAC CAS, lazy container/CLI, upload/auth/health hardening & dead-code pruning ([#44](https://github.com/FReak4L/PersianCraft/issues/44)) ([07942f6](https://github.com/FReak4L/PersianCraft/commit/07942f6ee98af4faf445e3dd007b77df603e8175))
* **nlp,captions,local-qa:** v7.2 Phase 2 Persian NLP, RTL captions, local TTS/SFX, rework_beat, characters & QA gates ([#51](https://github.com/FReak4L/PersianCraft/issues/51)) ([48de200](https://github.com/FReak4L/PersianCraft/commit/48de20013fc7852d037d740d867fc7a1d4318800))
* **render-hybrid-dtcg:** v7 Wave 5 pure-stdlib ffmpeg_spec, zero-Chrome video_plate, direct-seek contact sheets, Hybrid Pattern A/B assembly, single-pass audio master/QA & W3C DTCG v2.0 style engine ([#48](https://github.com/FReak4L/PersianCraft/issues/48)) ([dfe1c99](https://github.com/FReak4L/PersianCraft/commit/dfe1c994c1114c4162ccb5417cb6515249f540b1))
* **tests,ci:** v7 Wave 6 VideoGen pytest consolidation, slow markers, session fixtures & vulture/importtime CI gates ([#49](https://github.com/FReak4L/PersianCraft/issues/49)) ([4fdd71d](https://github.com/FReak4L/PersianCraft/commit/4fdd71d080e2eb191003df3194093d59802ca741))
* **tier2:** v7.2 Phase 3 opt-in pictex_pill renderer and Tier-2 Option [#5](https://github.com/FReak4L/PersianCraft/issues/5) micro-upgrades bundle ([#52](https://github.com/FReak4L/PersianCraft/issues/52)) ([068fd3c](https://github.com/FReak4L/PersianCraft/commit/068fd3c77f46dc38a0ccba0d3a9e867cfa1df51a))
* **videogen:** v7 Wave 4 Dec-2026 cost-per-second router, FLUX Schnell I2V arbitrage, normalized plate CAS, TaskGroup beats, Phase 1 preflight & Jenca pruning ([#47](https://github.com/FReak4L/PersianCraft/issues/47)) ([56fbee8](https://github.com/FReak4L/PersianCraft/commit/56fbee8887331b251a87e4884971f0a7dbbebd8d))
* **voice-local-cpu:** v7 Wave 3 ElevenLabs hybrid v4/v4_turbo savings, unrestricted local CPU DSP/Demucs/MMS/Matting & Persian NLP speedups ([#46](https://github.com/FReak4L/PersianCraft/issues/46)) ([18f81d1](https://github.com/FReak4L/PersianCraft/commit/18f81d196f7f1d2d58185178cb7d37c2b58c89f5))


### Bug Fixes

* **hardening,governor:** v7.2 Phase 1 security hardening, CAS/WAL locks & live resource governance ([#50](https://github.com/FReak4L/PersianCraft/issues/50)) ([73ec872](https://github.com/FReak4L/PersianCraft/commit/73ec8723428e3399498abcacb7d7bf1edf90d560))

## [2.1.0](https://github.com/FReak4L/PersianCraft/compare/persiancraft-studio-v2.0.0...persiancraft-studio-v2.1.0) (2026-12-13)


### Features

* **audio-qa:** v6 Track C broadcast audio mastering, ONNX NLP, Gate 4 QA & C2PA/EU AI Act guards ([#40](https://github.com/FReak4L/PersianCraft/issues/40)) ([d631842](https://github.com/FReak4L/PersianCraft/commit/d63184222d0fc3a23b14b73e761be8f44d7994f2))
* **audio,nlp:** 3-stem master with 50ms ramps & alimiter, float32 SFX bus/vault, ElevenLabs OAuth/SFX fix, 2-graph ONNX G2P & .pls lexicon ([#31](https://github.com/FReak4L/PersianCraft/issues/31)) ([d919b71](https://github.com/FReak4L/PersianCraft/commit/d919b719d9b2ff507fb7ca28f3c8591cb0592763))
* **cutaway:** add Blender 4.3-5.3 cutaway rig scripts and cartridge_9mm_parabellum prototype data ([#33](https://github.com/FReak4L/PersianCraft/issues/33)) ([4c1e1c4](https://github.com/FReak4L/PersianCraft/commit/4c1e1c48b360f6f35602373b5802b6584934a0cb))
* **cutaway:** add video_plate mode, multi-mode HUD compositor, ASS RTL captions, cutaway_studio theme & cutaway_explainer capsule ([#30](https://github.com/FReak4L/PersianCraft/issues/30)) ([05344d5](https://github.com/FReak4L/PersianCraft/commit/05344d5436daa971c413799edb14b0f2921926d9))
* **cutaway:** headless Blender 3D cel-shaded cutaway rig, manifest renderer & 9mm 3D assembly ([#36](https://github.com/FReak4L/PersianCraft/issues/36)) ([0629fbe](https://github.com/FReak4L/PersianCraft/commit/0629fbeedb5561e97cd2cb65041d891bc5de2396))
* **hardening:** V6 Architect Skill, fail-closed PR [#32](https://github.com/FReak4L/PersianCraft/issues/32) hook & Track A P0 (Domains 1-5) ([#38](https://github.com/FReak4L/PersianCraft/issues/38)) ([9e2114e](https://github.com/FReak4L/PersianCraft/commit/9e2114e8f58d8d07ad478adc975a5339dea6d28d))
* **video-gen:** modular AI video-gen providers, zero-credit API checker, WAI ledger & Rec. 709 plate bridge ([#37](https://github.com/FReak4L/PersianCraft/issues/37)) ([c7160ed](https://github.com/FReak4L/PersianCraft/commit/c7160ed83197779a12d8f92c2a040e47e25c6d92))
* **visual-3d:** v6 Track B broadcast Persian ASS, hardened FFmpeg & Blender 4.3-5.3 cutaway polish ([#39](https://github.com/FReak4L/PersianCraft/issues/39)) ([deebbd1](https://github.com/FReak4L/PersianCraft/commit/deebbd1b0ebfc5acec1f5af402c4c867399ce435))


### Bug Fixes

* **cutaway,voice:** fix libass RTL word order, multi-beat beat_id propagation, and omit seed on eleven_v4 ([#34](https://github.com/FReak4L/PersianCraft/issues/34)) ([4f2f7b9](https://github.com/FReak4L/PersianCraft/commit/4f2f7b9a8e3265bfd4f77930eb17caf55a13acf4))
* **cutaway:** harden ASS BiDi LRE/LRM isolation, spoken-caption sync, safe framing, and beat-midpoint contact sheet ([#35](https://github.com/FReak4L/PersianCraft/issues/35)) ([6f48ab6](https://github.com/FReak4L/PersianCraft/commit/6f48ab63952aa13fb3a84671b320848143f1f5f9))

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
