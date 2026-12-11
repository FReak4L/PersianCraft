# ADR-006: Composable Overlay Engine & Non-Destructive Monetization (`CompositionGraphV1`)

| Field | Value |
| --- | --- |
| **Status** | Accepted |
| **Date** | 2026-12-11 |
| **Scope** | Watermarks, BrandKits, Sponsor/Ad campaigns, Safe-Zone linting, Paid Placement compliance |
| **Related Contracts** | `BrandKitSpec`, `AdCampaignSpec`, `OverlayLayerSpec`, `ResolvedOverlayLayer`, `CompositionGraphV1`, `OverlayProvider`, `HookEvent.BEFORE_COMPOSE_LAYERS` |

## Context

Real-world Shorts channels evolve constantly: a channel rebrands its watermark, rotates a weekly sponsor lower-third banner, inserts a time-boxed mid-roll promo card with a QR code, or needs a clean-plate export (no watermark/ads) for syndication. Traditional video pipelines bake overlays directly into ad-hoc FFmpeg scripts, causing four recurring problems:

1. **Accidental Audio Re-Spend**: Swapping a sponsor banner or moving a logo triggers a full pipeline rebuild and wastes TTS credits if visuals are coupled to audio.
2. **UI Safe-Zone Collisions**: Watermarks, QR codes, or Persian RTL captions get covered by YouTube Shorts, Instagram Reels, or TikTok right-edge action icons and bottom caption chrome.
3. **Missed Paid Promotion Disclosure**: Inserting a sponsor overlay without setting `has_paid_product_placement=True` violates platform monetization policies.
4. **Core Code Edits per Overlay Type**: Adding a new promo card format (e.g., animated countdown badge or custom sandboxed HTML card) shouldn't require editing core orchestration code.

## Decision

PersianCraft Studio models all visual overlays and monetization assets through a **deterministic, plugin-extensible Composable Overlay Engine** that compiles into `CompositionGraphV1` strictly downstream of Audio CAS:

1. **Five-Source Layer Composition**:
   Layers merge from five explicit provenance sources (`ResolvedOverlayLayer.source`):
   - `brand_kit`: Channel `BrandKitSpec.watermark_layer` + `default_overlays`
   - `ad_campaign`: Active `AdCampaignSpec.layers` (gated by `AdCampaignSpec.is_active_at()` UTC date windows: `preroll`, `midroll`, `lower_third`, `endcard`, `persistent_badge`)
   - `project`: `ProjectSpecV1.custom_overlays`
   - `beat`: Beat-scoped `BeatSpec.beat_overlays`
   - `system`: `rtl_captions` (driven by `WordTimelineV1`) and optional `safe_zone_mask`
2. **Typed Layer Catalog (`OverlayLayerType`)**:
   First-class support for `watermark`, `sponsor_banner`, `midroll_ad`, `preroll_ad`, `cta_endcard`, `qr_promo`, `lower_third`, `progress_bar`, `rtl_captions`, `safe_zone_mask`, and sandboxed `custom_html`.
3. **Deterministic Spatial & Temporal Compilation**:
   - Every layer resolves to concrete `RectPx` coordinates on the `1080x1920` canvas via `AnchorPosition` (`top_left`..`bottom_right`, `full_canvas`, `custom_rect`) + `margin_x`/`margin_y`, ordered by `z_index` (`0..1000`), and scoped by `TimeWindowMs`.
   - `HookEvent.BEFORE_COMPOSE_LAYERS` and `HookEvent.AFTER_COMPOSE_LAYERS` allow zero-core-edit plugins to inject, filter, or rewrite layers dynamically.
   - `ProjectMeta.clean_plate_export=True` deterministically strips channel watermarks/ad overlays when producing clean archival or partner masters.
4. **Platform Safe-Zone Linter (`SafeZonePolicy`)**:
   - Validates every layer's `RectPx` against the active `safe_zone_profile` (`youtube_shorts`, `instagram_reels`, `tiktok`, `universal`).
   - `strict`: fails QA (`ERROR`) on overlap; `warn`: emits warning; `exempt`: allowed only for full-bleed backgrounds or debug masks.
5. **Automatic Monetization Compliance & Audio Ducking**:
   - Whenever any active `AdCampaignSpec` with `sets_paid_product_placement=True` or any `OverlayLayerSpec` with `is_paid_promotion=True` compiles into `CompositionGraphV1`, the engine sets `CompositionGraphV1.auto_paid_placement_triggered=True` and propagates `DisclosureProfile.has_paid_product_placement=True`.
   - Any layer or campaign specifying `audio_duck_db` (default `-6.0 dB` on `AdCampaignSpec`, bounded `-36.0..0.0 dB`) emits structured `CompositionGraphV1.audio_duck_windows` consumed directly by `AudioMasterProvider`.
6. **Zero-Core-Edit `OverlayProvider` Plugin Contract**:
   - Third-party or channel-specific overlay renderers implement `OverlayProvider` (`supported_layer_types()`, `build_render_descriptor(layer)`) and register in `PluginRegistry`.

## Alternatives Considered

- **Hardcoded FFmpeg Overlay Arguments**: Rejected. Prevents clean safe-zone validation, breaks clean-plate exports, and forces code changes whenever sponsor formats change.
- **Re-baking Audio with Ads**: Rejected. Coupling sponsor visuals to audio synthesis breaks Block CAS reuse and prevents rapid sponsor swaps across existing Shorts.

## Consequences & Guardrails

- **Positive**: Swapping a watermark, rotating an expired `AdCampaignSpec`, or re-targeting a Short from YouTube Shorts to TikTok safe zones burns **0 ElevenLabs credits**.
- **Positive**: Impossible to accidentally publish an active sponsor campaign without triggering `has_paid_product_placement` in the export checklist.
- **Guardrail**: `custom_html` layers run strictly sandboxed (no remote script execution, bounded render dimensions and memory) and remain subject to `SafeZonePolicy`.

## Verification Criteria

- Expired or disabled `AdCampaignSpec` entries (`is_active_at() == False`) emit zero layers and do not trigger `auto_paid_placement_triggered`.
- An active sponsor campaign automatically sets `auto_paid_placement_triggered=True` and populates `audio_duck_windows`.
- A `SafeZonePolicy.STRICT` watermark placed inside platform UI chrome fails `QACriticProvider` with an actionable `LinterIssue` (`severity="ERROR"`).
