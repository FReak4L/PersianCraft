"""Canonical Pydantic v2 domain schemas for PersianCraft Studio."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator

from persiancraft.core.security import SecurityViolationError, reject_line_break_spoofing

_SAFE_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
_SAFE_ID_RE = re.compile(_SAFE_ID_PATTERN)
_SCENE_TYPE_PATTERN = r"^[a-z][a-z0-9_]{1,47}$"

ASPECT_RATIO_DIMENSIONS: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350),
}

AspectRatio = Literal["9:16", "16:9", "1:1", "4:5"]
FormatProfile = Literal["shorts", "longform"]
SafeZoneProfileName = Literal[
    "youtube_shorts",
    "instagram_reels",
    "tiktok",
    "universal",
    "triple_safe",
    "youtube_16x9",
    "aparat_16x9",
    "instagram_feed_4x5",
    "square_1x1",
]
TransitionInKind = Literal[
    "cut",
    "crossfade",
    "slide_rtl",
    "zoom_through",
    "wipe",
    "camera_flow",
    "whip_pan_rtl",
    "whip_pan_ltr",
    "whip_pan_up",
    "whip_pan_down",
    "match_morph",
    "ink_wipe",
    "iris_reveal",
    "blueprint_wipe",
    "paper_snap",
    "warm_dissolve",
    "smash_cut",
    "freeze_scratch",
    "gutter_zoom",
    "occluder_wipe",
    "light_leak_flash",
    "paper_rip_wipe",
    "venetian_wipe",
    "zoom_punch_beat",
]


class PluginKind(StrEnum):
    DIRECTOR = "director"
    VOICE = "voice"
    ALIGNER = "aligner"
    MEDIA = "media"
    OVERLAY = "overlay"
    AUDIO_MASTER = "audio_master"
    RENDER = "render"
    QA_CRITIC = "qa_critic"
    EXPORT = "export"


class OverlayLayerType(StrEnum):
    WATERMARK = "watermark"
    SPONSOR_BANNER = "sponsor_banner"
    MIDROLL_AD = "midroll_ad"
    PREROLL_AD = "preroll_ad"
    CTA_ENDCARD = "cta_endcard"
    QR_PROMO = "qr_promo"
    LOWER_THIRD = "lower_third"
    PROGRESS_BAR = "progress_bar"
    RTL_CAPTIONS = "rtl_captions"
    SAFE_ZONE_MASK = "safe_zone_mask"
    CUSTOM_HTML = "custom_html"


class AnchorPosition(StrEnum):
    TOP_LEFT = "top_left"
    TOP_CENTER = "top_center"
    TOP_RIGHT = "top_right"
    CENTER_LEFT = "center_left"
    CENTER = "center"
    CENTER_RIGHT = "center_right"
    BOTTOM_LEFT = "bottom_left"
    BOTTOM_CENTER = "bottom_center"
    BOTTOM_RIGHT = "bottom_right"
    FULL_CANVAS = "full_canvas"
    CUSTOM_RECT = "custom_rect"


class SafeZonePolicy(StrEnum):
    STRICT = "strict"       # Must stay inside safe area; linter fails on overlap
    WARN = "warn"           # Emits warning on overlap
    EXEMPT = "exempt"       # Full-bleed background/debug mask only


class VoiceProvenance(StrEnum):
    OWN_CLONE = "own_clone"
    STOCK_AI = "stock_ai"
    HUMAN_RAW = "human_raw"
    LICENSED_THIRD_PARTY = "licensed_third_party"


class JobStage(StrEnum):
    DRAFT = "DRAFT"
    PREVIEW_LOCAL = "PREVIEW_LOCAL"
    SCRIPT_LOCKED = "SCRIPT_LOCKED"
    BUDGET_RESERVED = "BUDGET_RESERVED"
    CALLING_CLOUD = "CALLING_CLOUD"
    CAS_HIT = "CAS_HIT"
    CAS_COMMITTED = "CAS_COMMITTED"
    ALIGNED = "ALIGNED"
    MEDIA_READY = "MEDIA_READY"
    RENDERED = "RENDERED"
    MASTERED = "MASTERED"
    QA_PASS = "QA_PASS"  # noqa: S105
    EXPORTED = "EXPORTED"
    FAILED = "FAILED"


class RectPx(BaseModel):
    """Pixel-space bounding box on a multi-aspect canvas (up to 3840x3840)."""

    x: int = Field(ge=0, le=3840)
    y: int = Field(ge=0, le=3840)
    width: int = Field(ge=1, le=3840)
    height: int = Field(ge=1, le=3840)

    @property
    def x2(self) -> int:
        return self.x + self.width

    @property
    def y2(self) -> int:
        return self.y + self.height

    def intersects(self, other: RectPx) -> bool:
        return not (
            self.x2 <= other.x
            or other.x2 <= self.x
            or self.y2 <= other.y
            or other.y2 <= self.y
        )


class TimeWindowMs(BaseModel):
    """Optional temporal visibility window in milliseconds."""

    start_ms: int = Field(default=0, ge=0)
    end_ms: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_order(self) -> TimeWindowMs:
        if self.end_ms is not None and self.end_ms <= self.start_ms:
            raise ValueError("end_ms must be strictly greater than start_ms")
        return self


class TaslAttribution(BaseModel):
    """Mandatory TASL attribution for external stock/real photos."""

    title: str
    author: str
    source_url: str
    license_id: str  # e.g., CC0-1.0, CC-BY-4.0, Pexels, Pixabay; NC/ND blocked by linter!


class OverlayLayerSpec(BaseModel):
    """Composable video overlay layer (watermark, logo, sponsor ad, QR, CTA, captions, etc.)."""

    id: str = Field(min_length=1, max_length=64, pattern=_SAFE_ID_PATTERN)
    layer_type: OverlayLayerType
    plugin_id: str = Field(default="builtin_overlay")
    enabled: bool = True
    z_index: int = Field(default=50, ge=0, le=1000)
    anchor: AnchorPosition = AnchorPosition.TOP_LEFT
    rect: RectPx | None = None
    margin_x: int = Field(default=48, ge=0, le=400)
    margin_y: int = Field(default=240, ge=0, le=800)
    opacity: float = Field(default=0.9, ge=0.0, le=1.0)
    time_window: TimeWindowMs = Field(default_factory=TimeWindowMs)
    safe_zone_policy: SafeZonePolicy = SafeZonePolicy.STRICT
    animation_preset: str = "fade_in_out"
    is_paid_promotion: bool = False
    audio_duck_db: float | None = Field(default=None, ge=-36.0, le=0.0)
    asset_ref: str | None = None
    props: dict[str, Any] = Field(default_factory=dict)


class BrandKitSpec(BaseModel):
    """Channel-level modular identity kit (logo, watermark, voice, fonts, LUT, safe-zone)."""

    id: str = Field(min_length=1, max_length=64, pattern=_SAFE_ID_PATTERN)
    name: str = Field(min_length=1, max_length=120)
    default_lang: Literal["fa", "en"] = "fa"
    style_pack_id: str = "blueprint_puppet"
    typography_pack_id: str = "fa_bold_lalezar"
    safe_zone_profile: SafeZoneProfileName = "universal"
    default_voice_provider: str = "elevenlabs_rest"
    default_voice_id: str = ""
    default_model_id: str = "eleven_v4_turbo"
    voice_provenance: VoiceProvenance = VoiceProvenance.OWN_CLONE
    lut_asset_ref: str | None = None
    intro_sfx_id: str | None = None
    watermark_layer: OverlayLayerSpec | None = None
    default_overlays: list[OverlayLayerSpec] = Field(default_factory=list)
    metadata_templates: dict[str, str] = Field(default_factory=dict)


class AdCampaignSpec(BaseModel):
    """Modular sponsor/ad campaign attachable to channels or projects without re-rendering audio."""

    id: str = Field(min_length=1, max_length=64, pattern=_SAFE_ID_PATTERN)
    name: str = Field(min_length=1, max_length=120)
    sponsor_name: str = Field(min_length=1, max_length=120)
    enabled: bool = True
    placement: Literal["preroll", "midroll", "lower_third", "endcard", "persistent_badge"] = (
        "lower_third"
    )
    starts_at: datetime | None = None
    ends_at: datetime | None = None
    cta_text: str = ""
    promo_code: str | None = None
    qr_target_url: str | None = None
    audio_duck_db: float = Field(default=-6.0, ge=-36.0, le=0.0)
    sets_paid_product_placement: bool = True
    layers: list[OverlayLayerSpec] = Field(default_factory=list)

    @field_validator("starts_at", "ends_at")
    @classmethod
    def _normalize_utc_datetimes(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def _validate_schedule_window(self) -> AdCampaignSpec:
        if (
            self.starts_at is not None
            and self.ends_at is not None
            and self.ends_at <= self.starts_at
        ):
            raise ValueError("ends_at must be strictly greater than starts_at")
        return self

    def is_active_at(self, now: datetime | None = None) -> bool:
        if not self.enabled:
            return False
        ts = now or datetime.now(UTC)
        ts = ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)
        if self.starts_at and ts < self.starts_at:
            return False
        return not (self.ends_at and ts > self.ends_at)


class SfxCue(BaseModel):
    sfx_id: str
    offset_ms: int = Field(default=0, ge=0)
    gain_db: float = Field(default=-6.0, ge=-40.0, le=6.0)


class BeatSpec(BaseModel):
    """Single narrative beat (target 1.5-3.5s) with dual Persian tracks."""

    id: str = Field(
        min_length=1,
        max_length=64,
        json_schema_extra={"pattern": _SAFE_ID_PATTERN},
    )
    index: int = Field(ge=0)
    is_hook: bool = False
    display_text: str = Field(min_length=1, max_length=600)
    tts_text: str = Field(min_length=1, max_length=800)
    speaker_id: str = "narrator"
    voice_id_override: str | None = None
    tone_tag: str | None = None
    visual_mode: Literal[
        "hero_art", "real_photo", "vector_motion", "user_upload", "video_plate"
    ] = "vector_motion"
    target_duration_ms: int = Field(default=2500, ge=400, le=30000)
    asset_refs: list[str] = Field(default_factory=list)
    tasl_attributions: list[TaslAttribution] = Field(default_factory=list)
    camera_preset: str = "static"
    sfx_cues: list[SfxCue] = Field(default_factory=list)
    puppet_state: dict[str, Any] = Field(default_factory=dict)
    beat_overlays: list[OverlayLayerSpec] = Field(default_factory=list)
    scene_type: str = Field(default="blueprint_puppet", pattern=_SCENE_TYPE_PATTERN)
    scene_props: dict[str, Any] = Field(default_factory=dict)
    transition_in: TransitionInKind = "cut"
    transition_ms: int = Field(default=0, ge=0, le=1200)
    visual_offset_ms: int = Field(default=0, ge=-600, le=600)
    world_id: str | None = Field(default=None, max_length=64)

    @field_validator("id")
    @classmethod
    def _validate_beat_id(cls, value: str, info: ValidationInfo) -> str:
        if _SAFE_ID_RE.fullmatch(value):
            return value
        allow_legacy = bool(
            isinstance(info.context, dict) and info.context.get("allow_legacy_beat_ids")
        )
        if allow_legacy:
            if (
                "/" in value
                or "\\" in value
                or ".." in value
                or any(ord(ch) < 32 or ord(ch) == 0x7F for ch in value)
            ):
                raise ValueError(f"Unsafe legacy beat id rejected: {value!r}")
            return value
        raise ValueError(f"String should match pattern '{_SAFE_ID_PATTERN}'")

    @field_validator("display_text", "tts_text")
    @classmethod
    def _reject_uts55_spoofing(cls, value: str) -> str:
        try:
            return reject_line_break_spoofing(value)
        except SecurityViolationError as exc:
            raise ValueError(str(exc)) from exc


class AudioBlockSpec(BaseModel):
    """Semantic breath-group sent to TTS and cached in CAS (Block 0 = isolated Hook)."""

    block_index: int = Field(ge=0)
    is_hook_block: bool = False
    beat_ids: list[str]
    combined_tts_text: str
    speaker_id: str = "narrator"
    voice_id: str
    model_id: str
    cache_key: str = ""


class WordTiming(BaseModel):
    word: str
    display_word: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    beat_id: str | None = None
    speaker_id: str = "narrator"

    @model_validator(mode="after")
    def _validate_timing_order(self) -> WordTiming:
        if self.end_ms < self.start_ms:
            raise ValueError(
                f"end_ms ({self.end_ms}) must be greater than or equal to "
                f"start_ms ({self.start_ms})"
            )
        return self


class WordTimelineV1(BaseModel):
    """Normalized word-level timeline consumed by caption & puppet lip-sync renderers."""

    version: Literal["1.0"] = "1.0"
    source_aligner: str
    total_duration_ms: int = Field(ge=0)
    words: list[WordTiming] = Field(default_factory=list)
    token_crosswalk: list[dict[str, Any]] = Field(default_factory=list)


class AudioConfigSpec(BaseModel):
    voice_provider: str = "elevenlabs_rest"
    voice_id: str = ""
    model_id: str = "eleven_v4_turbo"
    stability: float = Field(default=0.45, ge=0.0, le=1.0)
    similarity_boost: float = Field(default=0.78, ge=0.0, le=1.0)
    clone_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    post_atempo: float = Field(default=1.05, ge=0.85, le=1.25)
    dialogue_mode: bool = False
    stereo_pan: float = Field(default=0.0, ge=-1.0, le=1.0)
    environment_id: str | None = None
    bgm_id: str | None = None
    duck_db: float = Field(default=-20.0, ge=-36.0, le=-6.0)
    target_lufs: float = Field(default=-14.0, ge=-24.0, le=-9.0)
    pronunciation_dict_version: str = "v1"
    seed: int | None = Field(default=42, ge=0, le=4294967295)


C2PA_MIN_SPEC_VERSION = "2.1"
_C2PA_VERSION_RE = re.compile(
    r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*))?"
)
IPTC_TRAINED_ALGORITHMIC_MEDIA_URI = (
    "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
)
EU_AI_ACT_ART50_ENFORCEABLE_DATE = "2026-08-02"


class DisclosureProfile(BaseModel):
    """YouTube 2026 Synthetic Media, C2PA >= 2.1, EU AI Act Art. 50 & Paid Promotion profile."""

    voice_provenance: VoiceProvenance = VoiceProvenance.OWN_CLONE
    realistic_synthetic_visuals: bool = False
    has_paid_product_placement: bool = False
    studio_disclosure_confirmed: bool = False
    c2pa_explicit_opt_in: bool = False
    c2pa_spec_version: str = C2PA_MIN_SPEC_VERSION
    eu_ai_act_art50_enabled: bool = False
    preserve_audio_provenance_watermark: bool = True
    youtube_synthetic_media_submitted: bool = False

    @field_validator("c2pa_spec_version")
    @classmethod
    def _validate_c2pa_spec_version(cls, value: str) -> str:
        cleaned = value.strip()
        if _C2PA_VERSION_RE.fullmatch(cleaned) is None:
            raise ValueError(
                f"c2pa_spec_version must be a strict ASCII numeric version >= "
                f"{C2PA_MIN_SPEC_VERSION}, got {value!r}"
            )
        parts = cleaned.split(".")
        major, minor = int(parts[0]), int(parts[1])
        if (major, minor) < (2, 1):
            raise ValueError(
                f"c2pa_spec_version must be >= {C2PA_MIN_SPEC_VERSION}, got {cleaned!r}"
            )
        return cleaned

    @model_validator(mode="after")
    def _validate_eu_art50_provenance(self) -> DisclosureProfile:
        if self.eu_ai_act_art50_enabled and not self.preserve_audio_provenance_watermark:
            raise ValueError(
                "EU AI Act Article 50 requires preserve_audio_provenance_watermark=True"
            )
        return self

    def requires_youtube_synthetic_label(self) -> bool:
        if self.realistic_synthetic_visuals:
            return True
        return self.voice_provenance in (
            VoiceProvenance.STOCK_AI,
            VoiceProvenance.LICENSED_THIRD_PARTY,
        )

    def build_c2pa_actions_assertion(self) -> dict[str, Any]:
        """Build a C2PA >= 2.1 ``c2pa.actions.v2`` assertion with IPTC trainedAlgorithmicMedia."""
        is_synthetic = (
            self.requires_youtube_synthetic_label()
            or self.voice_provenance == VoiceProvenance.OWN_CLONE
        )
        action_entry: dict[str, Any] = {"action": "c2pa.created"}
        if is_synthetic:
            action_entry["digitalSourceType"] = IPTC_TRAINED_ALGORITHMIC_MEDIA_URI
        return {
            "spec_version": self.c2pa_spec_version,
            "label": "c2pa.actions.v2",
            "data": {"actions": [action_entry]},
            "eu_ai_act_art50": {
                "enabled": bool(self.eu_ai_act_art50_enabled),
                "enforceable_since": EU_AI_ACT_ART50_ENFORCEABLE_DATE,
                "preserve_audio_provenance_watermark": bool(
                    self.preserve_audio_provenance_watermark
                ),
            },
        }


class ProjectMeta(BaseModel):
    id: str = Field(min_length=1, max_length=64, pattern=_SAFE_ID_PATTERN)
    title: str = Field(min_length=1, max_length=160)
    lang: Literal["fa", "en"] = "fa"
    brand_kit_id: str | None = None
    ad_campaign_id: str | None = None
    style_pack_id: str = "blueprint_puppet"
    typography_pack_id: str = "fa_bold_lalezar"
    safe_zone_profile: SafeZoneProfileName = "universal"
    aspect_ratio: AspectRatio = "9:16"
    format_profile: FormatProfile = "shorts"
    duration_band: Literal["fast_viral", "deep_explainer"] = "fast_viral"
    fps: Literal[30, 60] = 60
    width: int = Field(default=1080, ge=360, le=3840)
    height: int = Field(default=1920, ge=360, le=3840)
    clean_plate_export: bool = False
    status: JobStage = JobStage.DRAFT

    @model_validator(mode="after")
    def _sync_dimensions_from_aspect_ratio(self) -> ProjectMeta:
        default_w, default_h = ASPECT_RATIO_DIMENSIONS[self.aspect_ratio]
        if "width" not in self.model_fields_set:
            self.width = default_w
        if "height" not in self.model_fields_set:
            self.height = default_h
        return self


class CharacterSheetSpec(BaseModel):
    """Reusable cross-shot character identity referenced via ``@<id>`` in video prompts."""

    id: str = Field(pattern=_SAFE_ID_PATTERN)
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=600)
    reference_images: list[str] = Field(default_factory=list, max_length=8)
    wardrobe: str = Field(default="", max_length=300)
    style_tokens: list[str] = Field(default_factory=list, max_length=16)
    negative_prompt: str = Field(default="", max_length=400)

    @field_validator("name", "description", "wardrobe", "negative_prompt")
    @classmethod
    def check_no_spoofing(cls, value: str) -> str:
        try:
            return reject_line_break_spoofing(value).strip()
        except SecurityViolationError as exc:
            raise ValueError(str(exc)) from exc

    @field_validator("reference_images")
    @classmethod
    def check_reference_images(cls, items: list[str]) -> list[str]:
        cleaned: list[str] = []
        for raw in items:
            ref = str(raw).strip()
            if not ref:
                raise ValueError("CharacterSheetSpec.reference_images entries must be non-empty")
            cleaned.append(ref)
        return cleaned

    @field_validator("style_tokens")
    @classmethod
    def check_style_tokens(cls, items: list[str]) -> list[str]:
        return [str(tok).strip() for tok in items if str(tok).strip()]


class ProjectSpecV1(BaseModel):
    """Central versioned contract connecting all 9 PersianCraft Studio plugin layers."""

    schema_version: Literal["1.0"] = "1.0"
    project_meta: ProjectMeta
    beats: list[BeatSpec] = Field(min_length=1)
    hook_variants: list[list[BeatSpec]] = Field(default_factory=list)
    audio_config: AudioConfigSpec = Field(default_factory=AudioConfigSpec)
    custom_overlays: list[OverlayLayerSpec] = Field(default_factory=list)
    character_sheets: dict[str, CharacterSheetSpec] = Field(default_factory=dict)
    disclosure: DisclosureProfile = Field(default_factory=DisclosureProfile)
    extensions: dict[str, Any] = Field(default_factory=dict)

    @field_validator("character_sheets")
    @classmethod
    def ensure_character_sheet_keys(
        cls, sheets: dict[str, CharacterSheetSpec]
    ) -> dict[str, CharacterSheetSpec]:
        for key, sheet in sheets.items():
            if not _SAFE_ID_RE.fullmatch(key):
                raise ValueError(f"Invalid character_sheets key {key!r}")
            if sheet.id != key:
                raise ValueError(
                    f"character_sheets key {key!r} must match CharacterSheetSpec.id {sheet.id!r}"
                )
        return sheets

    @field_validator("beats")
    @classmethod
    def ensure_unique_beat_ids(cls, beats: list[BeatSpec]) -> list[BeatSpec]:
        ids = [b.id for b in beats]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate beat IDs are not allowed")
        return beats

    def total_target_duration_ms(self) -> int:
        return sum(b.target_duration_ms for b in self.beats)


def validate_stored_project_json(spec_json: str) -> ProjectSpecV1:
    """Validate stored project JSON with backward-compatible non-traversal legacy beat IDs."""
    return ProjectSpecV1.model_validate_json(
        spec_json,
        context={"allow_legacy_beat_ids": True},
    )


def validate_stored_project_dict(payload: dict[str, Any]) -> ProjectSpecV1:
    """Validate stored project dict with backward-compatible non-traversal legacy beat IDs."""
    return ProjectSpecV1.model_validate(
        payload,
        context={"allow_legacy_beat_ids": True},
    )


class ResolvedOverlayLayer(BaseModel):
    """Compiled overlay layer with concrete pixel rect, source provenance, and safe-zone check."""

    id: str
    layer_type: OverlayLayerType
    source: Literal["brand_kit", "ad_campaign", "project", "beat", "system"]
    plugin_id: str
    z_index: int
    rect: RectPx
    opacity: float
    time_window: TimeWindowMs
    safe_zone_policy: SafeZonePolicy
    safe_zone_ok: bool
    safe_zone_violations: list[str] = Field(default_factory=list)
    is_paid_promotion: bool = False
    audio_duck_db: float | None = None
    asset_ref: str | None = None
    props: dict[str, Any] = Field(default_factory=dict)


class CompositionGraphV1(BaseModel):
    """Deterministic compiled video composition graph ready for RenderBackend."""

    schema_version: Literal["1.0"] = "1.0"
    project_id: str
    aspect_ratio: str = "9:16"
    width: int = 1080
    height: int = 1920
    fps: int = 60
    total_duration_ms: int
    safe_zone_profile: str
    safe_area: RectPx
    layers: list[ResolvedOverlayLayer] = Field(default_factory=list)
    auto_paid_placement_triggered: bool = False
    audio_duck_windows: list[dict[str, Any]] = Field(default_factory=list)


class LinterIssue(BaseModel):
    rule_id: str
    severity: Literal["ERROR", "WARN", "INFO"]
    message: str
    beat_id: str | None = None
    layer_id: str | None = None


class QAReportV1(BaseModel):
    project_id: str
    passed: bool
    error_count: int
    warn_count: int
    issues: list[LinterIssue] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)


class PluginManifest(BaseModel):
    """Hot-swappable module manifest for dynamic plugin management."""

    id: str = Field(min_length=1, max_length=64)
    kind: PluginKind
    name: str
    version: str = "1.0.0"
    enabled: bool = True
    priority: int = Field(default=100, ge=0, le=1000)
    ram_budget_mb: int = Field(default=64, ge=0, le=4096)
    requires_network: bool = False
    requires_subprocess: bool = False
    capabilities: list[str] = Field(default_factory=list)
    config: dict[str, Any] = Field(default_factory=dict)
    description: str = ""
