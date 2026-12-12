"""Tests for PR-E ecosystem hardening (E1-E4 + D4)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from persiancraft.compositor.graph import CompositionGraphBuilder
from persiancraft.compositor.linter import ProjectLinter
from persiancraft.compositor.scene_content import fill_scene_text_defaults
from persiancraft.core.container import build_container
from persiancraft.core.domain import (
    AnchorPosition,
    BeatSpec,
    OverlayLayerSpec,
    OverlayLayerType,
    ProjectMeta,
    ProjectSpecV1,
    RectPx,
    TimeWindowMs,
)
from persiancraft.core.security import hash_password
from persiancraft.core.settings import Settings
from persiancraft.mcp_server import (
    AGENT_DOC_RESOURCES,
    PersianCraftMcpToolset,
    load_agent_doc,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NODE_BIN = shutil.which("node")


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        env="test",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        runtime_profile="6gb_studio",
        auth_disabled_in_tests=True,
        admin_username="admin",
        admin_password_hash=hash_password("TestPass!2026"),
        session_secret="test-session-secret-0123456789abcdef",
        min_free_disk_gib=0.01,
        min_free_ram_mib=1,
    )


def test_e1_kinetic_typo_marks_auto_copied_headline_only() -> None:
    auto = fill_scene_text_defaults("kinetic_typo", {}, "[excited] سلام دنیا")
    assert auto["headline"] == "سلام دنیا"
    assert auto["_headline_from_caption"] is True

    explicit = fill_scene_text_defaults("kinetic_typo", {"headline": "تیتر کوتاه"}, "متن طولانی")
    assert explicit["headline"] == "تیتر کوتاه"
    assert "_headline_from_caption" not in explicit


@pytest.mark.skipif(NODE_BIN is None, reason="node binary not installed")
def test_e1_and_d4_node_caption_suppression_and_product_badge_omission() -> None:
    assert NODE_BIN is not None
    overlays_url = (REPO_ROOT / "renderer" / "templates" / "overlays.js").as_uri()
    product_url = (REPO_ROOT / "renderer" / "scenes" / "product_showcase.mjs").as_uri()
    stage_html = (REPO_ROOT / "renderer" / "templates" / "stage.html").read_text(encoding="utf-8")
    assert "shouldSuppressSystemCaptions" in stage_html
    assert "suppressSystemCaptions" in stage_html

    script = f"""
import assert from "node:assert/strict";
import {{ renderCompositionLayers }} from {json.dumps(overlays_url)};
import {{ renderScene as renderProduct }} from {json.dumps(product_url)};

function makeDoc() {{
  class Node {{
    constructor(tag = "") {{
      this.tagName = tag.toLowerCase();
      this.children = [];
      this.attributes = {{}};
      this.style = {{}};
      this.className = "";
      this._text = "";
      this.ownerDocument = doc;
    }}
    get firstChild() {{ return this.children[0] || null; }}
    set textContent(v) {{ this._text = String(v); this.children = []; }}
    get textContent() {{
      return this.children.length ? this.children.map((c) => c.textContent).join("") : this._text;
    }}
    setAttribute(k, v) {{ this.attributes[k] = String(v); }}
    getAttribute(k) {{ return this.attributes[k] ?? null; }}
    appendChild(c) {{ this.children.push(c); return c; }}
    removeChild(c) {{
      const i = this.children.indexOf(c);
      if (i >= 0) this.children.splice(i, 1);
      return c;
    }}
    replaceChildren() {{ this.children = []; }}
  }}
  const doc = {{
    createElement: (t) => new Node(t),
    createTextNode: (txt) => {{ const n = new Node("#text"); n._text = String(txt); return n; }},
  }};
  return doc;
}}

const doc = makeDoc();
const root = doc.createElement("div");
const graph = {{
  width: 1080,
  height: 1920,
  fps: 60,
  total_duration_ms: 3000,
  layers: [
    {{
      id: "system_rtl_captions",
      layer_type: "rtl_captions",
      z_index: 90,
      rect: {{ x: 60, y: 1400, width: 840, height: 220 }},
      time_window: {{ start_ms: 0, end_ms: 3000 }},
      props: {{ lang: "fa" }},
    }},
    {{
      id: "user_custom_captions",
      layer_type: "rtl_captions",
      z_index: 95,
      rect: {{ x: 60, y: 1200, width: 840, height: 180 }},
      time_window: {{ start_ms: 0, end_ms: 3000 }},
      props: {{ lang: "fa" }},
    }},
  ],
}};

const normal = renderCompositionLayers(root, graph, 500, null);
assert.deepEqual(normal.renderedIds, ["system_rtl_captions", "user_custom_captions"]);

const suppressed = renderCompositionLayers(root, graph, 500, null, {{
  suppressSystemCaptions: true,
}});
assert.deepEqual(suppressed.renderedIds, ["user_custom_captions"]);

const host = doc.createElement("div");
renderProduct(null, host, {{
  width: 1080,
  height: 1920,
  beat: {{ props: {{ title: "محصول جدید", badge: "" }} }},
}});
assert.equal(host.textContent.includes("نسخه ویژه استودیو"), false);

const hostWithBadge = doc.createElement("div");
renderProduct(null, hostWithBadge, {{
  width: 1080,
  height: 1920,
  beat: {{ props: {{ title: "محصول جدید", badge: "تخفیف ویژه" }} }},
}});
assert.equal(hostWithBadge.textContent.includes("تخفیف ویژه"), true);
"""
    proc = subprocess.run(  # noqa: S603
        [NODE_BIN, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr


def test_e2_beat_overlay_id_collisions_are_namespaced_and_safe() -> None:
    ov1 = OverlayLayerSpec(
        id="callout",
        layer_type=OverlayLayerType.LOWER_THIRD,
        plugin_id="builtin_badge",
        anchor=AnchorPosition.CUSTOM_RECT,
        rect=RectPx(x=100, y=300, width=200, height=80),
        time_window=TimeWindowMs(start_ms=0, end_ms=1000),
        props={"text": "نکته ۱"},
    )
    ov2 = OverlayLayerSpec(
        id="callout",
        layer_type=OverlayLayerType.LOWER_THIRD,
        plugin_id="builtin_badge",
        anchor=AnchorPosition.CUSTOM_RECT,
        rect=RectPx(x=100, y=300, width=200, height=80),
        time_window=TimeWindowMs(start_ms=0, end_ms=1000),
        props={"text": "نکته ۲"},
    )
    disable_callout = OverlayLayerSpec(
        id="callout",
        layer_type=OverlayLayerType.LOWER_THIRD,
        plugin_id="builtin_badge",
        enabled=False,
        anchor=AnchorPosition.CUSTOM_RECT,
        rect=RectPx(x=100, y=300, width=200, height=80),
        time_window=TimeWindowMs(start_ms=0, end_ms=1000),
    )
    proj_ov = OverlayLayerSpec(
        id="proj_banner",
        layer_type=OverlayLayerType.LOWER_THIRD,
        plugin_id="builtin_badge",
        anchor=AnchorPosition.CUSTOM_RECT,
        rect=RectPx(x=100, y=300, width=200, height=80),
        time_window=TimeWindowMs(start_ms=0, end_ms=3000),
    )
    disable_proj = proj_ov.model_copy(update={"enabled": False})

    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="e2_ov", title="آزمون همپوشانی"),
        custom_overlays=[proj_ov],
        beats=[
            BeatSpec(
                id="b1",
                index=0,
                is_hook=True,
                display_text="اول",
                tts_text="اول",
                target_duration_ms=1500,
                beat_overlays=[ov1],
            ),
            BeatSpec(
                id="b2",
                index=1,
                display_text="دوم",
                tts_text="دوم",
                target_duration_ms=1500,
                beat_overlays=[ov2],
            ),
            BeatSpec(
                id="b3",
                index=2,
                display_text="سوم",
                tts_text="سوم",
                target_duration_ms=1500,
                beat_overlays=[disable_callout, disable_proj],
            ),
        ],
    )
    graph = CompositionGraphBuilder().compile(spec)
    by_id = {layer.id: layer for layer in graph.layers}
    assert "callout" in by_id
    assert by_id["callout"].props["beat_id"] == "b1"
    assert "b2__callout" in by_id
    assert by_id["b2__callout"].props["beat_id"] == "b2"
    assert by_id["b2__callout"].time_window.start_ms == 1500
    assert "proj_banner" not in by_id


def test_e2_namespaced_beat_overlay_never_clobbers_project_layer_and_disables_own() -> None:
    proj_keep = OverlayLayerSpec(
        id="b2__callout",
        layer_type=OverlayLayerType.LOWER_THIRD,
        plugin_id="builtin_badge",
        anchor=AnchorPosition.CUSTOM_RECT,
        rect=RectPx(x=100, y=300, width=200, height=80),
        time_window=TimeWindowMs(start_ms=0, end_ms=3000),
        props={"text": "PROJECT_KEEP"},
    )
    ov_b1 = proj_keep.model_copy(
        update={
            "id": "callout",
            "time_window": TimeWindowMs(start_ms=0, end_ms=1000),
            "props": {"text": "B1"},
        }
    )
    ov_b2 = ov_b1.model_copy(update={"props": {"text": "B2"}})
    ov_b2_disable = ov_b2.model_copy(update={"enabled": False})

    # (a) Pre-existing project layer named b2__callout survives via _2 suffixing
    spec_keep = ProjectSpecV1(
        project_meta=ProjectMeta(id="e2_keep", title="آزمون حفظ پروژه"),
        custom_overlays=[proj_keep],
        beats=[
            BeatSpec(
                id="b1",
                index=0,
                is_hook=True,
                display_text="اول",
                tts_text="اول",
                target_duration_ms=1500,
                beat_overlays=[ov_b1],
            ),
            BeatSpec(
                id="b2",
                index=1,
                display_text="دوم",
                tts_text="دوم",
                target_duration_ms=1500,
                beat_overlays=[ov_b2],
            ),
        ],
    )
    by_id_keep = {lyr.id: lyr for lyr in CompositionGraphBuilder().compile(spec_keep).layers}
    assert by_id_keep["b2__callout"].props["text"] == "PROJECT_KEEP"
    assert by_id_keep["callout"].props["beat_id"] == "b1"
    assert by_id_keep["b2__callout_2"].props["beat_id"] == "b2"

    # (b) b2 disabling its colliding overlay removes b2__callout_2 only (b1 & PROJECT_KEEP intact)
    spec_disable = spec_keep.model_copy(
        update={
            "beats": [
                spec_keep.beats[0],
                spec_keep.beats[1].model_copy(update={"beat_overlays": [ov_b2, ov_b2_disable]}),
            ]
        }
    )
    by_id_dis = {lyr.id: lyr for lyr in CompositionGraphBuilder().compile(spec_disable).layers}
    assert by_id_dis["b2__callout"].props["text"] == "PROJECT_KEEP"
    assert by_id_dis["callout"].props["beat_id"] == "b1"
    assert "b2__callout_2" not in by_id_dis


def test_e3_linter_checks_hook_variants_r07_wording_and_rules_json() -> None:
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="e3_hv", title="آزمون قلاب"),
        beats=[
            BeatSpec(
                id="b1",
                index=0,
                is_hook=True,
                display_text="یک خط خیلی طولانی که قطعا از بیست و هشت کاراکتر رد می شود و می شکند",
                tts_text="سلام",
            )
        ],
        hook_variants=[
            [
                BeatSpec(
                    id="hv1",
                    index=0,
                    is_hook=True,
                    display_text="كتاب تست",
                    tts_text="<break time='1s'/> كتاب [a] [b] [c]",
                    target_duration_ms=4200,
                    tone_tag="nonexistent_tone",
                )
            ]
        ],
    )
    report = ProjectLinter().lint(spec, live_run=True)
    r07 = next(i for i in report.issues if i.rule_id == "R07_LINE_LENGTH_OVERFLOW")
    assert "longest line " in r07.message
    assert "chars/line" not in r07.message

    hv_rules = {
        i.rule_id for i in report.issues if i.beat_id == "hook_variant[0].hv1"
    }
    assert {
        "R01_HOOK_DURATION",
        "R04_ARABIC_CODEPOINTS",
        "R14_PERSIAN_MODEL_SUPPORT",
        "R21_AUDIO_TAG_LIMIT",
        "R22_UNKNOWN_SCENE_OR_TONE",
    } <= hv_rules

    rules_cfg = json.loads((REPO_ROOT / "config" / "linter_rules.json").read_text(encoding="utf-8"))
    assert len(rules_cfg["rules"]) == 17
    assert "R23_SCENE_CONTENT_MISSING" in rules_cfg["canonical_rule_ids"]
    assert "R07_LINE_LENGTH_OVERFLOW" in rules_cfg["canonical_rule_ids"]


async def test_e4_validation_error_details_schema_catalog_and_tiers(tmp_path: Path) -> None:
    container = build_container(_settings(tmp_path))
    toolset = PersianCraftMcpToolset(container)
    try:
        with pytest.raises(ValidationError) as exc_info:
            ProjectMeta(id="bad id with spaces", title="آزمون")
        err_payload = toolset._exception_to_error(exc_info.value)
        assert err_payload["error"]["code"] == "validation_error"
        v_errs = err_payload["error"]["details"]["validation_errors"]
        assert isinstance(v_errs, list) and len(v_errs) == 1
        assert v_errs[0]["field"] == "id"
        assert v_errs[0]["message"]
        assert v_errs[0]["type"]

        all_cat = await toolset.catalog_list(kind="all")
        assert all_cat["ok"] is True
        assert "project_spec_schema" not in all_cat

        schema_cat = await toolset.catalog_list(kind="schema")
        assert schema_cat["ok"] is True
        assert "properties" in schema_cat["project_spec_schema"]
        assert "whiteboard_stroke" in schema_cat["scene_props_contracts"]
        assert "code_walkthrough" in schema_cat["scene_props_contracts"]
    finally:
        await container.aclose()

    assert "persiancraft://docs/tiers" in AGENT_DOC_RESOURCES
    tiers_doc = load_agent_doc("tiers.md")
    root_tiers = (REPO_ROOT / "TIERS.md").read_text(encoding="utf-8")
    assert tiers_doc == root_tiers
    assert "TIERS.md" in (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "persiancraft://docs/tiers" in load_agent_doc("agent_workflow.md")
    any_type_check: dict[str, Any] = schema_cat
    assert any_type_check["kind"] == "schema"
