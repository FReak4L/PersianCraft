# ADR-002: Persian-First Synthesis (`eleven_v4_turbo` / `eleven_v4`) & Dual-Track `BeatSpec`

| Field | Value |
| --- | --- |
| **Status** | Accepted |
| **Date** | 2026-12-11 |
| **Scope** | Persian NLP orthography, speech synthesis defaults, alignment crosswalk, disclosure |
| **Related Contracts** | `BeatSpec`, `AudioConfigSpec`, `WordTimelineV1`, `DisclosureProfile`, `BrandKitSpec` |

## Context

Persian (Farsi, `fa`) vertical videos present unique linguistic and rendering challenges that single-text TTS pipelines handle poorly:

1. **Display vs. Speech Divergence**: Viewer-facing Persian captions require clean modern orthography with proper ZWNJ / half-spaces (`\u200c`, e.g., `می‌خواهم`, `کتاب‌ها`), Persian digits or brand spelling, and zero stage directions. Conversely, neural TTS often needs explicit ezafe/vowel hints, phonetic Persian transliteration for English tech terms/acronyms, controlled pause punctuation, or inline `[audio tags]` to deliver natural pacing and emphasis.
2. **Latency, Cost & Expressiveness Trade-offs**: Fast-paced viral Shorts (`fast_viral`, 1.5–3.5 s beats) require snappy turnaround and predictable credit burn, while narrative explainers (`deep_explainer`) occasionally benefit from higher expressiveness.
3. **Caption Corruption from TTS Hints**: If TTS phonetic overrides or `[audio tags]` leak into captions, Persian RTL subtitles become unreadable.
4. **2026 Synthetic Media Disclosure**: Channels using a creator's own voice clone (`own_clone`) have different YouTube disclosure obligations than stock synthetic voices (`stock_ai`) or licensed third-party voices (`licensed_third_party`).

## Decision

1. **Model Tiering (`eleven_v4_turbo` Default + `eleven_v4` Expressive Option)**:
   - Default `BrandKitSpec.default_model_id` and `AudioConfigSpec.model_id` to `eleven_v4_turbo` for low-latency, high-clarity Persian speech and optimal credit efficiency.
   - Allow per-project or per-BrandKit escalation to `eleven_v4` when maximum prosodic expressiveness is required.
   - Standardize baseline Persian vocal parameters in `AudioConfigSpec`: `stability=0.45`, `similarity_boost=0.78`, `post_atempo=1.05` (tightens Shorts pacing without degrading TTS prosody), `seed=42`, and versioned `pronunciation_dict_version="v1"`.
2. **Mandatory Dual-Track `BeatSpec`**:
   - Every `BeatSpec` separates `display_text` (exact RTL text shown on screen) from `tts_text` (exact text dispatched to `VoiceProvider`).
   - `AlignerProvider` maps TTS timing back onto `display_text` via `WordTimelineV1.token_crosswalk`, stripping `[audio tags]` and preserving Persian ZWNJ integrity for RTL caption rendering.
3. **Explicit `VoiceProvenance` Compliance**:
   - Every `BrandKitSpec` and `ProjectSpecV1.disclosure` tracks `VoiceProvenance` (`own_clone | stock_ai | human_raw | licensed_third_party`).
   - `DisclosureProfile.requires_youtube_synthetic_label()` deterministically flags `True` whenever `realistic_synthetic_visuals` is enabled or `voice_provenance` is `stock_ai` or `licensed_third_party`.

## Alternatives Considered

- **Single Text Field with Regex Cleaning**: Rejected. Cannot cleanly handle English loanwords written in Latin script on screen (`FastAPI`) while pronounced phonetically in Persian TTS without fragile global regex dictionaries.
- **Using `eleven_v4` Everywhere by Default**: Rejected. Increases latency and credit cost unnecessarily for routine rapid-iteration Shorts where `eleven_v4_turbo` already achieves high intelligibility.

## Consequences & Guardrails

- **Positive**: Clean, broadcast-grade Persian RTL captions with zero leaked `[audio tags]` or awkward phonetic spellings.
- **Positive**: Deterministic `pronunciation_dict_version` and `seed` allow reproducible synthesis and reliable CAS hits.
- **Trade-off**: Script authors (and `DirectorProvider` plugins) must populate both `display_text` and `tts_text` per beat (they may be identical when no phonetic adjustment is needed).

## Verification Criteria

- `BeatSpec` validates non-empty `display_text` and `tts_text` fields.
- `WordTimelineV1` records both `word` (aligned TTS token) and `display_word` (caption token) plus `token_crosswalk`.
- `DisclosureProfile.requires_youtube_synthetic_label()` returns `False` for `own_clone` + non-realistic visuals, and `True` for `stock_ai`, `licensed_third_party`, or `realistic_synthetic_visuals=True`.
