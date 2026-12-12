# PersianCraft Studio — Ubiquitous Domain Glossary

Every module, database table, API route, and test uses these exact domain terms:

- **Project (`ProjectSpecV1`)**: A single video unit (9:16, 16:9, 1:1 or 4:5) containing metadata, script beats, voice/audio configuration, brand kit binding, optional ad campaign binding, custom overlay layers, and disclosure flags.
- **Beat (`BeatSpec`)**: A 1.5–4.0s narrative unit with dual Persian tracks (`display_text` for captions, `tts_text` for speech synthesis), visual mode, camera/motion cues, SFX cues, and optional puppet state.
- **AudioBlock (`AudioBlockSpec`)**: A semantic breath-group of beats sent to TTS and cached atomically in CAS. Block 0 (`hook`) is strictly isolated from Body blocks so Hook A/B variants burn zero Body credits.
- **WordTimeline (`WordTimelineV1`)**: Normalized word-level timing records (`word`, `display_word`, `start_ms`, `end_ms`, `beat_id`) mapped through `token_crosswalk` with `[audio tags]` stripped.
- **BrandKit (`BrandKitSpec`)**: Reusable per-channel identity bundle (logo/watermark layer preset, default voice & model, typography pack, style pack, color LUT, safe-zone profile, disclosure defaults).
- **AdCampaign (`AdCampaignSpec`)**: Modular monetization/promotion definition (pre-roll, mid-roll card, lower-third sponsor banner, QR promo, end-card CTA, audio ducking dB, active date window, auto `has_paid_product_placement` flag).
- **OverlayLayer (`OverlayLayerSpec`)**: Any composable visual element stacked on top of the base video canvas (`watermark`, `sponsor_banner`, `midroll_ad`, `cta_endcard`, `qr_promo`, `lower_third`, `progress_bar`, `rtl_captions`, `safe_zone_mask`, `custom_html`) governed by `z_index`, `time_window`, `anchor/rect`, `safe_zone_policy`, and `sandbox` rules.
- **CompositionGraph (`CompositionGraphV1`)**: The compiled, deterministic, safe-zone-validated, z-ordered layer tree produced by merging Base Canvas + BrandKit + AdCampaign + Project Overlays + RTL Captions before rendering.
- **CreditReservation (`CreditLedgerEntry`)**: A 2-phase atomic SQLite WAL reservation (`RESERVED -> COMMITTED | RELEASED`) that enforces per-request, per-job, and daily caps plus the instant `synthesis_kill_switch` prior to any paid cloud call.
- **PluginManifest**: Metadata contract (`id`, `kind`, `version`, `enabled`, `priority`, `ram_budget_mb`, `capabilities`, `config_schema`) registered in `PluginRegistry` for hot-swappable runtime management.
- **HookEvent**: Named async lifecycle event dispatched through `HookBus` (`before_script_lock`, `before_tts_spend`, `after_audio_commit`, `before_compose_layers`, `before_render`, `after_render`, `before_export`) enabling zero-core-edit extensions.
- **DisclosureProfile**: Compliance metadata tracking `voice_provenance` (`own_clone | stock_ai | human_raw | licensed_third_party`), `realistic_synthetic_visuals`, `has_paid_product_placement`, and the mandatory YouTube Studio checklist gate.
