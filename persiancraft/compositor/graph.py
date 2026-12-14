"""Deterministic multi-source overlay composition graph and safe-zone geometry engine."""

from __future__ import annotations

import hashlib
import json
import re
import stat
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from persiancraft.core.domain import (
    AdCampaignSpec,
    AnchorPosition,
    AudioConfigSpec,
    BrandKitSpec,
    CompositionGraphV1,
    DisclosureProfile,
    OverlayLayerSpec,
    OverlayLayerType,
    ProjectSpecV1,
    RectPx,
    ResolvedOverlayLayer,
    SafeZonePolicy,
    TimeWindowMs,
)

# Platform UI-clear safe areas on a 1080x1920 vertical 9:16 canvas.
# Synced verbatim with config/safe_zones.json.
# `universal` is the exact geometric intersection of YouTube Shorts, Instagram Reels, and TikTok:
# x=60..900 (left 60px, right 180px for engagement buttons), y=250..1370 (top 250px, bottom 550px).
DEFAULT_SAFE_ZONES: dict[str, RectPx] = {
    "youtube_shorts": RectPx(x=48, y=220, width=884, height=1240),
    "instagram_reels": RectPx(x=54, y=240, width=866, height=1200),
    "tiktok": RectPx(x=60, y=250, width=840, height=1120),
    "universal": RectPx(x=60, y=250, width=840, height=1120),
    "triple_safe": RectPx(x=50, y=380, width=840, height=1040),
    "youtube_16x9": RectPx(x=96, y=64, width=1728, height=860),
    "aparat_16x9": RectPx(x=96, y=72, width=1728, height=848),
    "instagram_feed_4x5": RectPx(x=54, y=90, width=972, height=1110),
    "square_1x1": RectPx(x=54, y=72, width=972, height=880),
}

_DEFAULT_AUDIO_CONFIG = AudioConfigSpec()
_DEFAULT_DISCLOSURE = DisclosureProfile()

DEFAULT_LAYER_DIMENSIONS: dict[OverlayLayerType, tuple[int, int]] = {
    OverlayLayerType.WATERMARK: (160, 64),
    OverlayLayerType.SPONSOR_BANNER: (820, 120),
    OverlayLayerType.MIDROLL_AD: (900, 520),
    OverlayLayerType.PREROLL_AD: (900, 520),
    OverlayLayerType.QR_PROMO: (220, 260),
    OverlayLayerType.LOWER_THIRD: (820, 130),
    OverlayLayerType.PROGRESS_BAR: (1080, 10),
    OverlayLayerType.RTL_CAPTIONS: (840, 220),
    OverlayLayerType.CTA_ENDCARD: (840, 480),
    OverlayLayerType.SAFE_ZONE_MASK: (1080, 1920),
    OverlayLayerType.CUSTOM_HTML: (800, 300),
}

PAID_AD_LAYER_TYPES: frozenset[OverlayLayerType] = frozenset(
    {
        OverlayLayerType.SPONSOR_BANNER,
        OverlayLayerType.MIDROLL_AD,
        OverlayLayerType.PREROLL_AD,
    }
)

LayerSource = Literal["brand_kit", "ad_campaign", "project", "beat", "system"]


@lru_cache(maxsize=32)
def _load_safe_zones_cached(
    resolved_path_str: str,
    mtime_ns: int,
    size: int,
) -> dict[str, RectPx]:
    """Parse and validate safe-zone JSON keyed by (resolved_path_str, mtime_ns, size)."""
    _ = (mtime_ns, size)
    zones = {name: rect.model_copy() for name, rect in DEFAULT_SAFE_ZONES.items()}
    raw = json.loads(Path(resolved_path_str).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        container = raw.get("profiles") or raw.get("safe_zones") or raw
        if isinstance(container, dict):
            for key, value in container.items():
                if not isinstance(value, dict):
                    continue
                safe_area_raw = value.get("safe_area")
                rect_data = safe_area_raw if isinstance(safe_area_raw, dict) else value
                if {"x", "y", "width", "height"} <= set(rect_data.keys()):
                    zones[str(key)] = RectPx.model_validate(rect_data)
    return zones


def load_safe_zones(config_path: Path | None = None) -> dict[str, RectPx]:
    """Load safe-zone profiles from JSON if present, falling back to DEFAULT_SAFE_ZONES."""
    if config_path is None:
        return {name: rect.model_copy() for name, rect in DEFAULT_SAFE_ZONES.items()}

    path = Path(config_path)
    try:
        st = path.stat()
    except OSError:
        return {name: rect.model_copy() for name, rect in DEFAULT_SAFE_ZONES.items()}
    if not stat.S_ISREG(st.st_mode):
        return {name: rect.model_copy() for name, rect in DEFAULT_SAFE_ZONES.items()}

    cached = _load_safe_zones_cached(str(path.resolve()), st.st_mtime_ns, st.st_size)
    return {name: rect.model_copy() for name, rect in cached.items()}


def resolve_safe_area_rect(
    spec: ProjectSpecV1,
    *,
    safe_zones_path: Path | None = None,
) -> RectPx:
    """Resolve and clamp the active safe-area rectangle for ``spec``'s canvas."""
    safe_zones = load_safe_zones(safe_zones_path)
    canvas_w = spec.project_meta.width
    canvas_h = spec.project_meta.height
    profile = spec.project_meta.safe_zone_profile
    safe_area = safe_zones.get(profile, DEFAULT_SAFE_ZONES["universal"])
    if safe_area.x2 > canvas_w or safe_area.y2 > canvas_h:
        clamped_x = min(safe_area.x, max(0, canvas_w - 1))
        clamped_y = min(safe_area.y, max(0, canvas_h - 1))
        safe_area = RectPx(
            x=clamped_x,
            y=clamped_y,
            width=max(1, min(safe_area.width, canvas_w - clamped_x)),
            height=max(1, min(safe_area.height, canvas_h - clamped_y)),
        )
    return safe_area


def resolve_layer_rect(
    layer: OverlayLayerSpec,
    canvas_w: int = 1080,
    canvas_h: int = 1920,
) -> RectPx:
    """Compute concrete pixel RectPx from explicit rect or anchor + margins + type defaults."""
    if layer.rect is not None:
        return layer.rect

    if layer.anchor == AnchorPosition.FULL_CANVAS:
        return RectPx(x=0, y=0, width=canvas_w, height=canvas_h)

    if layer.layer_type == OverlayLayerType.PROGRESS_BAR:
        default_w, default_h = (canvas_w, 10)
    elif layer.layer_type == OverlayLayerType.SAFE_ZONE_MASK:
        default_w, default_h = (canvas_w, canvas_h)
    else:
        default_w, default_h = DEFAULT_LAYER_DIMENSIONS.get(layer.layer_type, (800, 200))
    prop_w = layer.props.get("width")
    prop_h = layer.props.get("height")
    width = int(prop_w) if isinstance(prop_w, int) and prop_w > 0 else default_w
    height = int(prop_h) if isinstance(prop_h, int) and prop_h > 0 else default_h

    width = max(1, min(width, canvas_w))
    height = max(1, min(height, canvas_h))

    mx = layer.margin_x
    my = layer.margin_y
    anchor = layer.anchor

    if anchor in (
        AnchorPosition.TOP_LEFT,
        AnchorPosition.CENTER_LEFT,
        AnchorPosition.BOTTOM_LEFT,
        AnchorPosition.CUSTOM_RECT,
    ):
        x = mx
    elif anchor in (
        AnchorPosition.TOP_CENTER,
        AnchorPosition.CENTER,
        AnchorPosition.BOTTOM_CENTER,
    ):
        x = (canvas_w - width) // 2
    else:  # TOP_RIGHT, CENTER_RIGHT, BOTTOM_RIGHT
        x = canvas_w - width - mx

    if anchor in (
        AnchorPosition.TOP_LEFT,
        AnchorPosition.TOP_CENTER,
        AnchorPosition.TOP_RIGHT,
        AnchorPosition.CUSTOM_RECT,
    ):
        y = my
    elif anchor in (
        AnchorPosition.CENTER_LEFT,
        AnchorPosition.CENTER,
        AnchorPosition.CENTER_RIGHT,
    ):
        y = (canvas_h - height) // 2
    else:  # BOTTOM_LEFT, BOTTOM_CENTER, BOTTOM_RIGHT
        y = canvas_h - height - my

    x = max(0, min(x, canvas_w - width))
    y = max(0, min(y, canvas_h - height))
    return RectPx(x=x, y=y, width=width, height=height)


def check_safe_zone(
    rect: RectPx,
    safe_area: RectPx,
    policy: SafeZonePolicy,
    *,
    canvas_w: int | None = None,
    canvas_h: int | None = None,
) -> tuple[bool, list[str]]:
    """Verify whether rect fits inside safe_area and canvas bounds per SafeZonePolicy."""
    if policy == SafeZonePolicy.EXEMPT:
        exempt_violations: list[str] = []
        if canvas_w is not None and rect.x2 > canvas_w:
            exempt_violations.append("canvas_right")
        if canvas_h is not None and rect.y2 > canvas_h:
            exempt_violations.append("canvas_bottom")
        return len(exempt_violations) == 0, exempt_violations

    violations: list[str] = []
    if rect.y < safe_area.y:
        violations.append("top")
    if rect.y2 > safe_area.y2 or (canvas_h is not None and rect.y2 > canvas_h):
        violations.append("bottom")
    if rect.x < safe_area.x:
        violations.append("left")
    if rect.x2 > safe_area.x2 or (canvas_w is not None and rect.x2 > canvas_w):
        violations.append("right")
    return len(violations) == 0, violations


def _synthesize_ad_campaign_layer(
    campaign: AdCampaignSpec,
    safe_area: RectPx,
    total_duration_ms: int,
) -> OverlayLayerSpec:
    """Create a safe-zone-compliant default overlay layer from AdCampaignSpec metadata."""
    dur = max(1, total_duration_ms)
    layer_id = f"ad_{campaign.id}_{campaign.placement}"[:64]

    props: dict[str, object] = {
        "campaign_id": campaign.id,
        "campaign_name": campaign.name,
        "sponsor_name": campaign.sponsor_name,
        "placement": campaign.placement,
        "cta_text": campaign.cta_text,
    }
    if campaign.promo_code:
        props["promo_code"] = campaign.promo_code
    if campaign.qr_target_url:
        props["qr_target_url"] = campaign.qr_target_url

    if campaign.placement == "preroll":
        layer_type = OverlayLayerType.PREROLL_AD
        height = min(520, safe_area.height)
        rect = RectPx(
            x=safe_area.x,
            y=safe_area.y + (safe_area.height - height) // 2,
            width=safe_area.width,
            height=height,
        )
        window = TimeWindowMs(start_ms=0, end_ms=min(3000, dur))
        z_index = 80
    elif campaign.placement == "midroll":
        layer_type = OverlayLayerType.MIDROLL_AD
        height = min(520, safe_area.height)
        rect = RectPx(
            x=safe_area.x,
            y=safe_area.y + (safe_area.height - height) // 2,
            width=safe_area.width,
            height=height,
        )
        mid_start = max(0, (dur // 2) - 1500) if dur > 3000 else 0
        mid_end = min(dur, mid_start + 3000)
        if mid_end <= mid_start:
            mid_start, mid_end = 0, dur
        window = TimeWindowMs(start_ms=mid_start, end_ms=mid_end)
        z_index = 80
    elif campaign.placement == "endcard":
        layer_type = OverlayLayerType.CTA_ENDCARD
        height = min(480, safe_area.height)
        rect = RectPx(
            x=safe_area.x,
            y=safe_area.y + (safe_area.height - height) // 2,
            width=safe_area.width,
            height=height,
        )
        end_start = max(0, dur - 3000)
        if end_start >= dur:
            end_start = 0
        window = TimeWindowMs(start_ms=end_start, end_ms=dur)
        z_index = 85
    elif campaign.placement == "persistent_badge":
        layer_type = OverlayLayerType.SPONSOR_BANNER
        width = min(420, safe_area.width)
        height = min(88, safe_area.height)
        rect = RectPx(x=safe_area.x, y=safe_area.y, width=width, height=height)
        window = TimeWindowMs(start_ms=0, end_ms=dur)
        z_index = 70
    else:  # lower_third
        layer_type = OverlayLayerType.SPONSOR_BANNER
        width = min(820, safe_area.width)
        height = min(120, safe_area.height)
        rect = RectPx(
            x=safe_area.x + (safe_area.width - width) // 2,
            y=max(safe_area.y, safe_area.y2 - height - 240),
            width=width,
            height=height,
        )
        start_ms = 2000 if dur > 2500 else 0
        end_ms = min(dur, start_ms + 5000)
        window = TimeWindowMs(start_ms=start_ms, end_ms=end_ms)
        z_index = 70

    return OverlayLayerSpec(
        id=layer_id,
        layer_type=layer_type,
        plugin_id="builtin_ad_campaign",
        enabled=True,
        z_index=z_index,
        anchor=AnchorPosition.CUSTOM_RECT,
        rect=rect,
        opacity=0.95,
        time_window=window,
        safe_zone_policy=SafeZonePolicy.STRICT,
        is_paid_promotion=campaign.sets_paid_product_placement,
        audio_duck_db=campaign.audio_duck_db,
        props=props,
    )


def resolve_effective_spec(
    spec: ProjectSpecV1,
    brand_kit: BrandKitSpec | None,
) -> ProjectSpecV1:
    """Return a non-mutating copy of spec inheriting unset/default audio & disclosure fields."""
    resolved = spec.model_copy(deep=True)
    if brand_kit is None:
        return resolved

    audio_updates: dict[str, object] = {}
    if not resolved.audio_config.voice_id.strip() and brand_kit.default_voice_id.strip():
        audio_updates["voice_id"] = brand_kit.default_voice_id.strip()

    if (
        resolved.audio_config.voice_provider == _DEFAULT_AUDIO_CONFIG.voice_provider
        and brand_kit.default_voice_provider.strip()
        and brand_kit.default_voice_provider != _DEFAULT_AUDIO_CONFIG.voice_provider
    ):
        audio_updates["voice_provider"] = brand_kit.default_voice_provider.strip()

    if (
        resolved.audio_config.model_id == _DEFAULT_AUDIO_CONFIG.model_id
        and brand_kit.default_model_id.strip()
        and brand_kit.default_model_id != _DEFAULT_AUDIO_CONFIG.model_id
    ):
        audio_updates["model_id"] = brand_kit.default_model_id.strip()

    if audio_updates:
        resolved = resolved.model_copy(
            update={"audio_config": resolved.audio_config.model_copy(update=audio_updates)}
        )

    if (
        "voice_provenance" not in spec.disclosure.model_fields_set
        and resolved.disclosure.voice_provenance == _DEFAULT_DISCLOSURE.voice_provenance
        and brand_kit.voice_provenance != _DEFAULT_DISCLOSURE.voice_provenance
    ):
        resolved = resolved.model_copy(
            update={
                "disclosure": resolved.disclosure.model_copy(
                    update={"voice_provenance": brand_kit.voice_provenance}
                )
            }
        )

    return resolved


def _clamp_beat_time_window(
    window: TimeWindowMs,
    beat_start_ms: int,
    beat_end_ms: int,
) -> TimeWindowMs:
    """Translate beat-relative windows into project time and clamp to [beat_start, beat_end]."""
    abs_start = beat_start_ms + window.start_ms
    abs_end = beat_start_ms + window.end_ms if window.end_ms is not None else beat_end_ms

    clamped_start = max(beat_start_ms, min(abs_start, beat_end_ms - 1))
    clamped_end = max(clamped_start + 1, min(abs_end, beat_end_ms))
    return TimeWindowMs(start_ms=clamped_start, end_ms=clamped_end)


def _safe_beat_overlay_base(beat_id: str, layer_id: str) -> str:
    """Build a `_SAFE_ID_PATTERN`-compliant base overlay ID (<=56 chars for collision suffixes)."""
    safe_beat = re.sub(r"[^A-Za-z0-9_-]+", "_", beat_id).strip("_") or "beat"
    safe_layer = re.sub(r"[^A-Za-z0-9_-]+", "_", layer_id).strip("_") or "layer"
    raw_base = f"{safe_beat}__{safe_layer}"
    if safe_beat == beat_id and safe_layer == layer_id and len(raw_base) <= 56:
        return raw_base
    digest = hashlib.sha256(f"{beat_id}:{layer_id}".encode()).hexdigest()[:8]
    prefix = raw_base[: 56 - 9].rstrip("_") or "beat"
    return f"{prefix}_{digest}"


class CompositionGraphBuilder:
    """Compiles 5 modular overlay sources into a deterministic safe-zone-validated graph."""

    def compile(
        self,
        spec: ProjectSpecV1,
        *,
        brand_kit: BrandKitSpec | None = None,
        ad_campaign: AdCampaignSpec | None = None,
        safe_zones_path: Path | None = None,
        now: datetime | None = None,
    ) -> CompositionGraphV1:
        """Compile 5 modular overlay sources into a CompositionGraphV1."""
        canvas_w = spec.project_meta.width
        canvas_h = spec.project_meta.height
        profile = spec.project_meta.safe_zone_profile
        safe_area = resolve_safe_area_rect(spec, safe_zones_path=safe_zones_path)
        total_duration_ms = spec.total_target_duration_ms()

        merged: dict[str, tuple[OverlayLayerSpec, LayerSource]] = {}

        # 1. BrandKit watermark + default overlays
        if brand_kit is not None:
            if brand_kit.watermark_layer is not None and brand_kit.watermark_layer.enabled:
                merged[brand_kit.watermark_layer.id] = (brand_kit.watermark_layer, "brand_kit")
            for layer in brand_kit.default_overlays:
                if layer.enabled:
                    merged[layer.id] = (layer, "brand_kit")

        # 2. Active AdCampaign explicit layers or synthesized default layer
        campaign_active = ad_campaign is not None and ad_campaign.is_active_at(now)
        if campaign_active and ad_campaign is not None:
            if ad_campaign.layers:
                for layer in ad_campaign.layers:
                    if layer.enabled:
                        effective_layer = layer.model_copy(
                            update={
                                "is_paid_promotion": (
                                    layer.is_paid_promotion
                                    or ad_campaign.sets_paid_product_placement
                                ),
                                "audio_duck_db": (
                                    layer.audio_duck_db
                                    if layer.audio_duck_db is not None
                                    else ad_campaign.audio_duck_db
                                ),
                            }
                        )
                        merged[effective_layer.id] = (effective_layer, "ad_campaign")
            else:
                synthesized = _synthesize_ad_campaign_layer(
                    ad_campaign, safe_area, total_duration_ms
                )
                merged[synthesized.id] = (synthesized, "ad_campaign")

        # 3. Project-level custom overlays (same ID overrides or disables BrandKit/AdCampaign layer)
        for layer in spec.custom_overlays:
            if not layer.enabled:
                merged.pop(layer.id, None)
            else:
                merged[layer.id] = (layer, "project")

        # 4. Per-beat overlays clamped/offset to cumulative [beat_start_ms, beat_end_ms]
        beat_overlay_keys: dict[tuple[str, str], str] = {}
        owner_by_key: dict[str, tuple[str, str]] = {}
        cursor_ms = 0
        for beat in spec.beats:
            beat_start_ms = cursor_ms
            beat_end_ms = cursor_ms + beat.target_duration_ms
            for layer in beat.beat_overlays:
                ownership = (beat.id, layer.id)
                if not layer.enabled:
                    if ownership in beat_overlay_keys:
                        allocated_key = beat_overlay_keys.pop(ownership)
                        owner_by_key.pop(allocated_key, None)
                        merged.pop(allocated_key, None)
                    elif layer.id in merged and merged[layer.id][1] != "beat":
                        merged.pop(layer.id, None)
                    continue
                clamped_window = _clamp_beat_time_window(
                    layer.time_window, beat_start_ms, beat_end_ms
                )
                beat_props = dict(layer.props)
                beat_props.setdefault("beat_id", beat.id)
                if ownership in beat_overlay_keys:
                    target_id = beat_overlay_keys[ownership]
                elif layer.id not in merged or merged[layer.id][1] != "beat":
                    target_id = layer.id
                else:
                    base_id = _safe_beat_overlay_base(beat.id, layer.id)
                    candidate = base_id
                    suffix = 2
                    while candidate in merged:
                        suffix_tag = f"_{suffix}"
                        candidate = f"{base_id[: 64 - len(suffix_tag)]}{suffix_tag}"
                        suffix += 1
                    target_id = candidate
                beat_overlay_keys[ownership] = target_id
                owner_by_key[target_id] = ownership
                clamped_layer = layer.model_copy(
                    update={
                        "id": target_id,
                        "time_window": clamped_window,
                        "props": beat_props,
                    }
                )
                merged[target_id] = (clamped_layer, "beat")
            cursor_ms = beat_end_ms

        # 5. System RTL captions layer (unless user/brand/project already defined one)
        has_captions = any(
            layer.layer_type == OverlayLayerType.RTL_CAPTIONS for layer, _ in merged.values()
        )
        if not has_captions:
            caption_height = min(220, safe_area.height)
            caption_rect = RectPx(
                x=safe_area.x,
                y=safe_area.y2 - caption_height,
                width=safe_area.width,
                height=caption_height,
            )
            system_captions = OverlayLayerSpec(
                id="system_rtl_captions",
                layer_type=OverlayLayerType.RTL_CAPTIONS,
                plugin_id="builtin_rtl_captions",
                enabled=True,
                z_index=90,
                anchor=AnchorPosition.CUSTOM_RECT,
                rect=caption_rect,
                opacity=1.0,
                time_window=TimeWindowMs(
                    start_ms=0, end_ms=total_duration_ms if total_duration_ms > 0 else None
                ),
                safe_zone_policy=SafeZonePolicy.STRICT,
                props={
                    "lang": spec.project_meta.lang,
                    "typography_pack_id": spec.project_meta.typography_pack_id,
                },
            )
            merged[system_captions.id] = (system_captions, "system")

        # Resolve geometry, safe-zone compliance, paid placement flag, and ducking windows.
        resolved_layers: list[ResolvedOverlayLayer] = []
        audio_duck_windows: list[dict[str, Any]] = []
        paid_triggered = bool(
            campaign_active and ad_campaign is not None and ad_campaign.sets_paid_product_placement
        )

        for layer, source in merged.values():
            rect = resolve_layer_rect(
                layer,
                canvas_w=canvas_w,
                canvas_h=canvas_h,
            )
            safe_ok, violations = check_safe_zone(
                rect,
                safe_area,
                layer.safe_zone_policy,
                canvas_w=canvas_w,
                canvas_h=canvas_h,
            )

            if layer.is_paid_promotion or layer.layer_type in PAID_AD_LAYER_TYPES:
                paid_triggered = True

            resolved = ResolvedOverlayLayer(
                id=layer.id,
                layer_type=layer.layer_type,
                source=source,
                plugin_id=layer.plugin_id,
                z_index=layer.z_index,
                rect=rect,
                opacity=layer.opacity,
                time_window=layer.time_window,
                safe_zone_policy=layer.safe_zone_policy,
                safe_zone_ok=safe_ok,
                safe_zone_violations=violations,
                is_paid_promotion=layer.is_paid_promotion,
                audio_duck_db=layer.audio_duck_db,
                asset_ref=layer.asset_ref,
                props=dict(layer.props),
            )
            resolved_layers.append(resolved)

            if layer.audio_duck_db is not None and layer.audio_duck_db < 0.0:
                window_end = (
                    layer.time_window.end_ms
                    if layer.time_window.end_ms is not None
                    else total_duration_ms
                )
                audio_duck_windows.append(
                    {
                        "source_id": layer.id,
                        "source": source,
                        "start_ms": layer.time_window.start_ms,
                        "end_ms": window_end,
                        "duck_db": layer.audio_duck_db,
                    }
                )

        # Deterministic ordering by (z_index, time_window.start_ms, id).
        resolved_layers.sort(key=lambda ly: (ly.z_index, ly.time_window.start_ms, ly.id))
        audio_duck_windows.sort(
            key=lambda w: (int(w["start_ms"]), int(w["end_ms"]), str(w["source_id"]))
        )

        return CompositionGraphV1(
            project_id=spec.project_meta.id,
            aspect_ratio=spec.project_meta.aspect_ratio,
            width=canvas_w,
            height=canvas_h,
            fps=spec.project_meta.fps,
            total_duration_ms=total_duration_ms,
            safe_zone_profile=profile,
            safe_area=safe_area,
            layers=resolved_layers,
            auto_paid_placement_triggered=paid_triggered,
            audio_duck_windows=audio_duck_windows,
        )
