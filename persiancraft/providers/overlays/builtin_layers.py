"""Built-in and Sponsor/Ad OverlayProviders producing sandboxed HTML/CSS/SVG descriptors."""

from __future__ import annotations

import html
import re
from typing import Any

from persiancraft.core.domain import (
    OverlayLayerSpec,
    OverlayLayerType,
    PluginKind,
    PluginManifest,
    RectPx,
    SafeZonePolicy,
)

# Universal strictest safe area on 1080x1920 vertical canvas
_UNIVERSAL_SAFE_AREA = RectPx(x=60, y=250, width=840, height=1120)
_ASPECT_DEFAULT_SAFE_AREAS: dict[tuple[int, int], RectPx] = {
    (1080, 1920): _UNIVERSAL_SAFE_AREA,
    (1920, 1080): RectPx(x=96, y=64, width=1728, height=860),
    (1080, 1350): RectPx(x=54, y=90, width=972, height=1110),
    (1080, 1080): RectPx(x=54, y=72, width=972, height=880),
}
_SAFE_ANIM_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_SCRIPT_TAG_RE = re.compile(r"<\s*/?\s*script[^>]*>", re.IGNORECASE)
_EVENT_HANDLER_RE = re.compile(r"\bon[a-z]+\s*=", re.IGNORECASE)
_JS_SCHEME_RE = re.compile(r"javascript\s*:", re.IGNORECASE)


def _sanitize_animation_class(preset: str) -> str:
    cleaned = _SAFE_ANIM_RE.sub("-", preset.strip().lower()).strip("-")
    return f"sc-anim-{cleaned or 'fade-in-out'}"


def _sanitize_custom_html(raw: str) -> str:
    """Strip executable script vectors while preserving safe escaped text fallback."""
    stripped = _SCRIPT_TAG_RE.sub("", raw)
    stripped = _EVENT_HANDLER_RE.sub("data-blocked=", stripped)
    stripped = _JS_SCHEME_RE.sub("blocked:", stripped)
    return html.escape(stripped)


def _default_safe_area_for_canvas(canvas_width: int, canvas_height: int) -> RectPx:
    preset = _ASPECT_DEFAULT_SAFE_AREAS.get((canvas_width, canvas_height))
    if preset is not None:
        return preset
    margin_x = max(16, int(round(canvas_width * 0.05)))
    margin_y = max(16, int(round(canvas_height * 0.06)))
    return RectPx(
        x=margin_x,
        y=margin_y,
        width=max(1, canvas_width - 2 * margin_x),
        height=max(1, canvas_height - 2 * margin_y),
    )


def _check_safe_zone_ok(
    layer: OverlayLayerSpec,
    safe_area: RectPx = _UNIVERSAL_SAFE_AREA,
) -> bool:
    if layer.safe_zone_policy == SafeZonePolicy.EXEMPT or layer.rect is None:
        return True
    r = layer.rect
    s = safe_area
    return r.x >= s.x and r.y >= s.y and r.x2 <= s.x2 and r.y2 <= s.y2


def _base_css(layer: OverlayLayerSpec) -> str:
    rules = [
        f"opacity:{layer.opacity:.3f}",
        f"z-index:{layer.z_index}",
        "position:absolute",
        "box-sizing:border-box",
    ]
    if layer.rect is not None:
        rules.extend(
            [
                f"left:{layer.rect.x}px",
                f"top:{layer.rect.y}px",
                f"width:{layer.rect.width}px",
                f"height:{layer.rect.height}px",
            ]
        )
    else:
        rules.extend([f"margin:{layer.margin_y}px {layer.margin_x}px"])
    return ";".join(rules) + ";"


class BuiltinOverlayProvider:
    """Primary OverlayProvider supporting all 11 OverlayLayerType values."""

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="builtin_overlay",
            kind=PluginKind.OVERLAY,
            name="Built-in Sandboxed Overlay Provider",
            version="1.0.0",
            enabled=True,
            priority=10,
            ram_budget_mb=32,
            requires_network=False,
            requires_subprocess=False,
            capabilities=[t.value for t in OverlayLayerType],
            config={"sandbox": True},
            description="Renders watermark, captions, CTA, progress, safe-zone, and custom layers.",
        )

    def healthcheck(self) -> dict[str, Any]:
        return {
            "ok": True,
            "sandbox": True,
            "supported_count": len(OverlayLayerType),
        }

    def supported_layer_types(self) -> list[str]:
        return [t.value for t in OverlayLayerType]

    def build_render_descriptor(
        self,
        layer: OverlayLayerSpec,
        canvas_width: int = 1080,
        canvas_height: int = 1920,
        *,
        safe_area: RectPx | None = None,
    ) -> dict[str, Any]:
        anim_class = _sanitize_animation_class(layer.animation_preset)
        active_safe_area = safe_area or _default_safe_area_for_canvas(canvas_width, canvas_height)
        safe_ok = _check_safe_zone_ok(layer, active_safe_area)
        css = _base_css(layer)
        layer_id_esc = html.escape(layer.id, quote=True)
        lt = layer.layer_type

        if lt == OverlayLayerType.WATERMARK:
            label = html.escape(str(layer.props.get("label", "")))
            markup = (
                f'<div class="sc-layer sc-watermark {anim_class}" data-layer-id="{layer_id_esc}">'
                f"<span>{label}</span></div>"
            )
        elif lt == OverlayLayerType.PROGRESS_BAR:
            fill = html.escape(str(layer.props.get("fill_color", "#38BDF8")), quote=True)
            track = html.escape(
                str(layer.props.get("track_color", "rgba(255,255,255,0.22)")), quote=True
            )
            bar_h = layer.rect.height if layer.rect is not None else 10
            markup = (
                f'<svg class="sc-layer sc-progress {anim_class}" data-layer-id="{layer_id_esc}" '
                f'viewBox="0 0 {canvas_width} {bar_h}" preserveAspectRatio="none">'
                f'<rect width="{canvas_width}" height="{bar_h}" fill="{track}"/>'
                f'<rect class="sc-progress-fill" width="0" height="{bar_h}" fill="{fill}"/></svg>'
            )
        elif lt == OverlayLayerType.RTL_CAPTIONS:
            text = html.escape(str(layer.props.get("text", "")))
            markup = (
                f'<div dir="rtl" class="sc-layer sc-rtl-captions {anim_class}" '
                f'data-layer-id="{layer_id_esc}">{text}</div>'
            )
        elif lt == OverlayLayerType.SAFE_ZONE_MASK:
            markup = (
                f'<svg class="sc-layer sc-safe-mask {anim_class}" data-layer-id="{layer_id_esc}" '
                f'viewBox="0 0 {canvas_width} {canvas_height}">'
                f'<rect x="{active_safe_area.x}" y="{active_safe_area.y}" '
                f'width="{active_safe_area.width}" height="{active_safe_area.height}" '
                f'fill="none" stroke="#22C55E" stroke-width="4" stroke-dasharray="12 8"/></svg>'
            )
        elif lt == OverlayLayerType.CTA_ENDCARD:
            headline = html.escape(str(layer.props.get("headline", "Subscribe")))
            btn = html.escape(str(layer.props.get("button_label", "Follow")))
            markup = (
                f'<div class="sc-layer sc-cta-endcard {anim_class}" data-layer-id="{layer_id_esc}">'
                f'<h2>{headline}</h2><span class="sc-cta-btn">{btn}</span></div>'
            )
        elif lt == OverlayLayerType.LOWER_THIRD:
            title = html.escape(str(layer.props.get("title", "")))
            subtitle = html.escape(str(layer.props.get("subtitle", "")))
            markup = (
                f'<div class="sc-layer sc-lower-third {anim_class}" data-layer-id="{layer_id_esc}">'
                f"<strong>{title}</strong><span>{subtitle}</span></div>"
            )
        elif lt == OverlayLayerType.CUSTOM_HTML:
            safe_body = _sanitize_custom_html(str(layer.props.get("html", "")))
            markup = (
                f'<div class="sc-layer sc-custom-html {anim_class}" data-layer-id="{layer_id_esc}">'
                f"{safe_body}</div>"
            )
        else:
            # Delegate sponsor/ad/qr types with clean escaped card structure
            label = html.escape(
                str(layer.props.get("headline") or layer.props.get("sponsor_name") or lt.value)
            )
            cta = html.escape(str(layer.props.get("cta_text", "")))
            markup = (
                f'<div class="sc-layer sc-{lt.value} {anim_class}" data-layer-id="{layer_id_esc}">'
                f"<strong>{label}</strong><span>{cta}</span></div>"
            )

        return {
            "layer_id": layer.id,
            "layer_type": lt.value,
            "plugin_id": self.manifest.id,
            "sandbox": True,
            "opacity": layer.opacity,
            "z_index": layer.z_index,
            "anchor": layer.anchor.value,
            "rect": layer.rect.model_dump() if layer.rect else None,
            "time_window": layer.time_window.model_dump(),
            "safe_zone_policy": layer.safe_zone_policy.value,
            "safe_zone_ok": safe_ok,
            "animation_class": anim_class,
            "is_paid_promotion": layer.is_paid_promotion,
            "audio_duck_db": layer.audio_duck_db,
            "html": markup,
            "css": css,
        }


class SponsorAdOverlayProvider:
    """Specialized OverlayProvider for sponsor banners, mid/pre-roll cards, and QR promos."""

    _SUPPORTED = (
        OverlayLayerType.SPONSOR_BANNER,
        OverlayLayerType.MIDROLL_AD,
        OverlayLayerType.PREROLL_AD,
        OverlayLayerType.QR_PROMO,
        OverlayLayerType.LOWER_THIRD,
        OverlayLayerType.CTA_ENDCARD,
    )

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="sponsor_ad_overlay",
            kind=PluginKind.OVERLAY,
            name="Sponsor & Ad Campaign Overlay Provider",
            version="1.0.0",
            enabled=True,
            priority=20,
            ram_budget_mb=32,
            requires_network=False,
            requires_subprocess=False,
            capabilities=[t.value for t in self._SUPPORTED],
            config={"sandbox": True, "auto_disclosure_badge": True},
            description="Renders sandboxed sponsor banners, mid/pre-roll cards, and QR promos.",
        )

    def healthcheck(self) -> dict[str, Any]:
        return {
            "ok": True,
            "sandbox": True,
            "supported_count": len(self._SUPPORTED),
        }

    def supported_layer_types(self) -> list[str]:
        return [t.value for t in self._SUPPORTED]

    def build_render_descriptor(
        self,
        layer: OverlayLayerSpec,
        canvas_width: int = 1080,
        canvas_height: int = 1920,
        *,
        safe_area: RectPx | None = None,
    ) -> dict[str, Any]:
        anim_class = _sanitize_animation_class(layer.animation_preset)
        active_safe_area = safe_area or _default_safe_area_for_canvas(canvas_width, canvas_height)
        safe_ok = _check_safe_zone_ok(layer, active_safe_area)
        css = _base_css(layer)
        layer_id_esc = html.escape(layer.id, quote=True)
        sponsor = html.escape(str(layer.props.get("sponsor_name", "Sponsor")))
        cta = html.escape(str(layer.props.get("cta_text", "")))
        promo_code = html.escape(str(layer.props.get("promo_code", "")))
        disclosure = html.escape(str(layer.props.get("disclosure_label", "Paid Promotion")))
        lt = layer.layer_type

        badge_html = (
            f'<span class="sc-disclosure-badge">{disclosure}</span>'
            if layer.is_paid_promotion
            else ""
        )
        promo_html = f'<code class="sc-promo-code">{promo_code}</code>' if promo_code else ""

        if lt == OverlayLayerType.QR_PROMO:
            target_url = html.escape(str(layer.props.get("qr_target_url", "")), quote=True)
            caption = html.escape(str(layer.props.get("caption", "Scan QR")))
            markup = (
                f'<div class="sc-layer sc-qr-promo {anim_class}" data-layer-id="{layer_id_esc}" '
                f'data-qr-target="{target_url}">'
                f"{badge_html}"
                f'<svg class="sc-qr-frame" viewBox="0 0 120 120">'
                f'<rect x="4" y="4" width="112" height="112" rx="8" fill="#FFFFFF" '
                f'stroke="#0F172A" stroke-width="4"/></svg>'
                f'<span class="sc-qr-caption">{caption}</span></div>'
            )
        else:
            markup = (
                f'<div class="sc-layer sc-ad-{lt.value} {anim_class}" '
                f'data-layer-id="{layer_id_esc}">'
                f"{badge_html}"
                f'<strong class="sc-sponsor-name">{sponsor}</strong>'
                f'<span class="sc-sponsor-cta">{cta}</span>'
                f"{promo_html}</div>"
            )

        return {
            "layer_id": layer.id,
            "layer_type": lt.value,
            "plugin_id": self.manifest.id,
            "sandbox": True,
            "opacity": layer.opacity,
            "z_index": layer.z_index,
            "anchor": layer.anchor.value,
            "rect": layer.rect.model_dump() if layer.rect else None,
            "time_window": layer.time_window.model_dump(),
            "safe_zone_policy": layer.safe_zone_policy.value,
            "safe_zone_ok": safe_ok,
            "animation_class": anim_class,
            "is_paid_promotion": layer.is_paid_promotion,
            "audio_duck_db": layer.audio_duck_db,
            "disclosure_badge": disclosure if layer.is_paid_promotion else None,
            "html": markup,
            "css": css,
        }
