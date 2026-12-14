"""Hypothesis property-based and stateful tests for Persian NLP & CompositionGraph."""

from __future__ import annotations

import re
from typing import Literal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from persiancraft.compositor.graph import (
    DEFAULT_SAFE_ZONES,
    CompositionGraphBuilder,
    check_safe_zone,
)
from persiancraft.core.domain import (
    AnchorPosition,
    BeatSpec,
    BrandKitSpec,
    OverlayLayerSpec,
    OverlayLayerType,
    ProjectMeta,
    ProjectSpecV1,
    RectPx,
    SafeZonePolicy,
    TimeWindowMs,
)
from persiancraft.core.persian import (
    ARABIC_CODEPOINTS,
    NBSP,
    ZWNJ,
    has_arabic_codepoints,
    has_audio_tags,
    isolate_bidi_html,
    normalize_persian,
    strip_audio_tags,
    wrap_rtl_caption_lines,
)

pytestmark = pytest.mark.slow

SafeZoneName = Literal[
    "universal",
    "triple_safe",
    "youtube_shorts",
    "instagram_reels",
    "tiktok",
]

SAFE_ZONE_PROFILES: tuple[SafeZoneName, ...] = (
    "universal",
    "triple_safe",
    "youtube_shorts",
    "instagram_reels",
    "tiktok",
)

# --- Strategies for Persian Unicode, Arabic variants, ZWNJ/NBSP, Latin brands & tags ---

_PERSIAN_CHARS = st.characters(min_codepoint=0x0600, max_codepoint=0x06FF)
_ARABIC_AND_SPECIAL = st.sampled_from(
    [
        *ARABIC_CODEPOINTS,
        ZWNJ,
        NBSP,
        " ",
        "\n",
        "۰",
        "۱",
        "۲",
        "۵",
        "۹",
        "،",
        "؛",
        "؟",
        "!",
        ".",
        "<",
        ">",
        "&",
    ]
)
_LATIN_BRANDS = st.sampled_from(
    [
        "PersianCraft",
        "iPhone 17",
        "Python3.12",
        "GPT-5",
        "AI",
        "4K",
        "$99.9",
        "100%",
        "C++",
    ]
)
_PERSIAN_WORD = st.text(
    alphabet=st.one_of(
        _PERSIAN_CHARS,
        st.sampled_from([*ARABIC_CODEPOINTS, ZWNJ]),
    ),
    min_size=1,
    max_size=10,
)
_AUDIO_TAG_INNER = st.text(
    alphabet=st.characters(
        min_codepoint=0x0061,
        max_codepoint=0x007A,
    ),
    min_size=1,
    max_size=16,
).map(lambda s: f"[{s}]")

_IPA_MARKER = st.text(
    alphabet=st.characters(
        min_codepoint=0x0061,
        max_codepoint=0x007A,
    ),
    min_size=2,
    max_size=12,
).map(lambda s: f"/{s}/")

PERSIAN_MIXED_TEXT = st.lists(
    st.one_of(
        _PERSIAN_WORD,
        _LATIN_BRANDS,
        _ARABIC_AND_SPECIAL,
        st.sampled_from(["در", "به", "از", "با", "که", "را", f"می{ZWNJ}روم"]),
    ),
    min_size=0,
    max_size=20,
).map("".join)

TAGGED_PERSIAN_TEXT = st.lists(
    st.one_of(
        _PERSIAN_WORD,
        _LATIN_BRANDS,
        _AUDIO_TAG_INNER,
        _IPA_MARKER,
        st.sampled_from(["در", "را", "۵۰", "2026"]),
    ),
    min_size=0,
    max_size=16,
).map(" ".join)

_BDI_TAG_RE = re.compile(r'<bdi dir="ltr">[^<>]*</bdi>')


@settings(max_examples=40, deadline=None)
@given(text=PERSIAN_MIXED_TEXT)
def test_normalize_persian_idempotent_and_no_arabic_codepoints(text: str) -> None:
    once = normalize_persian(text)
    twice = normalize_persian(once)
    assert twice == once
    assert not has_arabic_codepoints(once)
    for ch in ARABIC_CODEPOINTS:
        assert ch not in once


@settings(max_examples=40, deadline=None)
@given(text=TAGGED_PERSIAN_TEXT)
def test_strip_audio_tags_idempotent_and_removes_all_tags(text: str) -> None:
    cleaned, _spans = strip_audio_tags(text)
    cleaned_again, spans_again = strip_audio_tags(cleaned)
    assert cleaned_again == cleaned
    assert spans_again == []
    assert not has_audio_tags(cleaned)


@settings(max_examples=40, deadline=None)
@given(text=PERSIAN_MIXED_TEXT)
def test_isolate_bidi_html_escapes_angles_and_balances_bdi(text: str) -> None:
    rendered = isolate_bidi_html(text)
    assert rendered.count('<bdi dir="ltr">') == rendered.count("</bdi>")
    # After removing every well-formed non-nested <bdi dir="ltr">...</bdi> span,
    # zero raw '<' or '>' characters may remain.
    outside_bdi = _BDI_TAG_RE.sub("", rendered)
    assert "<" not in outside_bdi
    assert ">" not in outside_bdi


@settings(max_examples=40, deadline=None)
@given(
    text=PERSIAN_MIXED_TEXT,
    max_chars=st.integers(min_value=6, max_value=40),
    max_lines=st.integers(min_value=1, max_value=5),
)
def test_wrap_rtl_caption_lines_respects_max_lines_and_preserves_content(
    text: str,
    max_chars: int,
    max_lines: int,
) -> None:
    lines = wrap_rtl_caption_lines(
        text,
        max_chars_per_line=max_chars,
        max_lines=max_lines,
    )
    assert len(lines) <= max_lines
    original_non_ws = re.sub(r"\s+", "", text)
    wrapped_non_ws = re.sub(r"\s+", "", "".join(lines))
    assert wrapped_non_ws == original_non_ws


# --- Stateful CompositionGraphBuilder RuleBasedStateMachine ---

_LAYER_IDS = st.sampled_from(
    [
        "wm_main",
        "badge_top",
        "sponsor_bar",
        "qr_corner",
        "cta_box",
        "custom_note",
        "beat_callout",
    ]
)

_OVERLAY_TYPES = st.sampled_from(
    [
        OverlayLayerType.WATERMARK,
        OverlayLayerType.SPONSOR_BANNER,
        OverlayLayerType.QR_PROMO,
        OverlayLayerType.LOWER_THIRD,
        OverlayLayerType.PROGRESS_BAR,
        OverlayLayerType.CTA_ENDCARD,
        OverlayLayerType.CUSTOM_HTML,
    ]
)

_ANCHORS = st.sampled_from(list(AnchorPosition))
_POLICIES = st.sampled_from(list(SafeZonePolicy))


@st.composite
def overlay_layer_strategy(draw: st.DrawFn) -> OverlayLayerSpec:
    layer_id = draw(_LAYER_IDS)
    layer_type = draw(_OVERLAY_TYPES)
    z_index = draw(st.integers(min_value=0, max_value=200))
    anchor = draw(_ANCHORS)
    margin_x = draw(st.integers(min_value=0, max_value=300))
    margin_y = draw(st.integers(min_value=0, max_value=600))
    policy = draw(_POLICIES)
    start_ms = draw(st.integers(min_value=0, max_value=3000))
    duration_ms = draw(st.one_of(st.none(), st.integers(min_value=100, max_value=3000)))
    end_ms = None if duration_ms is None else start_ms + duration_ms

    use_explicit_rect = draw(st.booleans())
    rect: RectPx | None = None
    if use_explicit_rect:
        width = draw(st.integers(min_value=20, max_value=840))
        height = draw(st.integers(min_value=20, max_value=600))
        x = draw(st.integers(min_value=0, max_value=1080 - width))
        y = draw(st.integers(min_value=0, max_value=1920 - height))
        rect = RectPx(x=x, y=y, width=width, height=height)

    return OverlayLayerSpec(
        id=layer_id,
        layer_type=layer_type,
        enabled=True,
        z_index=z_index,
        anchor=anchor,
        rect=rect,
        margin_x=margin_x,
        margin_y=margin_y,
        time_window=TimeWindowMs(start_ms=start_ms, end_ms=end_ms),
        safe_zone_policy=policy,
    )


class CompositionGraphStateMachine(RuleBasedStateMachine):
    """Stateful model testing brand_kit/project/beat overlays, overrides & safe zones."""

    def __init__(self) -> None:
        super().__init__()
        self.builder = CompositionGraphBuilder()
        self.safe_zone_profile: SafeZoneName = "universal"
        self.brand_overlays: list[OverlayLayerSpec] = []
        self.project_overlays: list[OverlayLayerSpec] = []
        self.beat0_overlays: list[OverlayLayerSpec] = []
        self.beat1_overlays: list[OverlayLayerSpec] = []

    @rule(layer=overlay_layer_strategy())
    def add_brand_kit_overlay(self, layer: OverlayLayerSpec) -> None:
        self.brand_overlays.append(layer)

    @rule(layer=overlay_layer_strategy())
    def add_project_overlay(self, layer: OverlayLayerSpec) -> None:
        self.project_overlays.append(layer)

    @rule(layer=overlay_layer_strategy(), beat_index=st.sampled_from([0, 1]))
    def add_beat_overlay(self, layer: OverlayLayerSpec, beat_index: int) -> None:
        if beat_index == 0:
            self.beat0_overlays.append(layer)
        else:
            self.beat1_overlays.append(layer)

    @rule(layer_id=_LAYER_IDS, scope=st.sampled_from(["project", "beat0", "beat1"]))
    def disable_overlay_by_id(self, layer_id: str, scope: str) -> None:
        disabled = OverlayLayerSpec(
            id=layer_id,
            layer_type=OverlayLayerType.CUSTOM_HTML,
            enabled=False,
        )
        if scope == "project":
            self.project_overlays.append(disabled)
        elif scope == "beat0":
            self.beat0_overlays.append(disabled)
        else:
            self.beat1_overlays.append(disabled)

    @rule(profile=st.sampled_from(SAFE_ZONE_PROFILES))
    def switch_safe_zone_profile(self, profile: SafeZoneName) -> None:
        self.safe_zone_profile = profile

    @invariant()
    def graph_invariants_hold(self) -> None:
        brand_kit = BrandKitSpec(
            id="bk_prop",
            name="Prop BrandKit",
            safe_zone_profile=self.safe_zone_profile,
            default_overlays=list(self.brand_overlays),
        )
        spec = ProjectSpecV1(
            project_meta=ProjectMeta(
                id="proj_prop",
                title="تست گراف ترکیبی",
                brand_kit_id=brand_kit.id,
                safe_zone_profile=self.safe_zone_profile,
            ),
            beats=[
                BeatSpec(
                    id="b0",
                    index=0,
                    is_hook=True,
                    display_text="سلام دنیا",
                    tts_text="سلام دنیا",
                    target_duration_ms=2500,
                    beat_overlays=list(self.beat0_overlays),
                ),
                BeatSpec(
                    id="b1",
                    index=1,
                    is_hook=False,
                    display_text="ادامه داستان فارسی",
                    tts_text="ادامه داستان فارسی",
                    target_duration_ms=3000,
                    beat_overlays=list(self.beat1_overlays),
                ),
            ],
            custom_overlays=list(self.project_overlays),
        )

        graph = self.builder.compile(spec, brand_kit=brand_kit)
        expected_safe_area = DEFAULT_SAFE_ZONES[self.safe_zone_profile]
        assert graph.safe_zone_profile == self.safe_zone_profile
        assert graph.safe_area == expected_safe_area

        # 1. Deterministic ordering by (z_index, time_window.start_ms, id)
        sort_keys = [(ly.z_index, ly.time_window.start_ms, ly.id) for ly in graph.layers]
        assert sort_keys == sorted(sort_keys)

        # 2. Unique resolved IDs
        ids = [ly.id for ly in graph.layers]
        assert len(ids) == len(set(ids))

        # 3. Valid RectPx inside 1080x1920 and exact safe_zone_ok / violation flags
        for ly in graph.layers:
            r = ly.rect
            assert 0 <= r.x < r.x2 <= 1080
            assert 0 <= r.y < r.y2 <= 1920
            expected_ok, expected_violations = check_safe_zone(
                r, graph.safe_area, ly.safe_zone_policy
            )
            assert ly.safe_zone_ok is expected_ok
            assert ly.safe_zone_violations == expected_violations


TestCompositionGraphStateMachine = CompositionGraphStateMachine.TestCase
TestCompositionGraphStateMachine.settings = settings(
    max_examples=25,
    stateful_step_count=15,
    deadline=None,
)
