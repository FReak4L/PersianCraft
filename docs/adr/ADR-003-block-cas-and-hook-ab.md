# ADR-003: Block-Level Content-Addressed Storage (CAS) & Isolated Hook A/B Architecture

| Field | Value |
| --- | --- |
| **Status** | Accepted |
| **Date** | 2026-12-11 |
| **Scope** | Audio caching, Hook A/B retention testing, credit efficiency |
| **Related Contracts** | `AudioBlockSpec`, `ProjectSpecV1.hook_variants`, `JobStage.CAS_HIT`, `Settings.resolved_cas_dir()` |

## Context

In short-form vertical video (YouTube Shorts, Reels, TikTok), the opening 2–5 seconds (**Hook**) account for the majority of swipe-away retention variance. Creators routinely test 2–5 alternate hooks while keeping the rest of the 30–55 second **Body** unchanged.

Naively synthesizing an entire script as a single monolithic TTS request causes two major failure modes:
1. **Wasteful Credit Burn**: Tweaking a single word in the Hook or fixing one pronunciation error in Beat 7 forces re-synthesis of the entire script, burning 100% of credits again.
2. **Noisy Sentence-by-Sentence Prosody**: Conversely, synthesizing every single 1.5-second beat independently breaks natural Persian breath-group intonation and increases per-request API overhead.

## Decision

PersianCraft Studio implements **Semantic Block-Level CAS with Strict Block 0 Hook Isolation**:

1. **Breath-Group Chunking (`AudioBlockSpec`)**:
   - Beats are grouped into semantic `AudioBlockSpec` breath-groups.
   - **Invariant**: Block 0 (`block_index=0`, `is_hook_block=True`) contains ONLY hook beats (`BeatSpec.is_hook=True`) and is NEVER merged with Body beats (`block_index >= 1`).
2. **Deterministic Content-Addressed Key (`cache_key`)**:
   - Each `AudioBlockSpec` computes a SHA-256 `cache_key` from the canonical normalized synthesis tuple:
     `(voice_provider, voice_id, model_id, normalized_tts_text, stability, similarity_boost, clone_strength, pronunciation_dict_version, seed, output_format="pcm_24000")`.
   - Visual fields (`visual_mode`, `camera_preset`, `beat_overlays`, `custom_overlays`, `BrandKitSpec` watermark, `AdCampaignSpec`) are deliberately **excluded** from `cache_key`.
3. **Atomic Storage in `assets/audio_cas/`**:
   - Each cache entry stores raw PCM 24 kHz audio and its raw character alignment JSON sidecar using write-to-temp + `os.replace()` atomic rename so crashes or OOM kills never leave half-written cache artifacts.
4. **Zero-Body-Spend Hook A/B Variants**:
   - `ProjectSpecV1.hook_variants` enables rendering multiple hook openings against the exact same Body `AudioBlockSpec` list.
   - Only the new Hook Block 0 triggers `CALLING_CLOUD`; all Body blocks resolve to `JobStage.CAS_HIT` at **0 credits**.

## Alternatives Considered

- **Whole-Script Caching**: Rejected. A 3-word Hook A/B test invalidates 100% of the Body audio.
- **Per-Beat Single-Sentence Caching**: Rejected as default because 1.5-second micro-beats sound choppy without breath-group context; however, a single beat can still form a 1-beat block when speaker or voice overrides change (`speaker_id` / `voice_id_override`).

## Consequences & Guardrails

- **Positive**: Hook A/B testing burns only ~10–15% of full-script credits per variant; visual/overlay/sponsor iterations burn **0 credits**.
- **Positive**: Re-running a failed render or mastering pass never re-spends TTS credits.
- **Guardrail**: Any change to `pronunciation_dict_version`, `model_id`, `seed`, or `tts_text` automatically rotates `cache_key` so stale audio is never served.
- **Guardrail**: `AudioBlockSpec` respects speaker/voice boundaries so multi-speaker dialogue never merges two different voices into one block.

## Verification Criteria

- Identical `AudioBlockSpec` inputs produce byte-identical SHA-256 `cache_key` values across restarts.
- Modifying only Hook beats (`is_hook=True`) leaves all Body `cache_key` hashes unchanged (`CAS_HIT`).
- Modifying only `BrandKitSpec` watermarks or `AdCampaignSpec` overlays leaves **all** `cache_key` hashes unchanged.
