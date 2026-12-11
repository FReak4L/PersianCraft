"""DirectorProviders for interactive LLM prompt handoff and direct manual editing."""

from __future__ import annotations

from typing import Any

from persiancraft.core.domain import PluginKind, PluginManifest, ProjectSpecV1


class InteractiveHandoffDirector:
    """Builds a structured interactive handoff package for external/human script direction."""

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="interactive_handoff",
            kind=PluginKind.DIRECTOR,
            name="Interactive Handoff Director",
            version="1.0.0",
            enabled=True,
            priority=10,
            ram_budget_mb=32,
            requires_network=False,
            requires_subprocess=False,
            capabilities=["interactive_prompt", "json_schema_handoff", "hook_variants", "fa", "en"],
            config={"include_hook_variants": True},
            description="Produces structured ProjectSpecV1 handoff packets for script iteration.",
        )

    def healthcheck(self) -> dict[str, Any]:
        return {"ok": True, "mode": "interactive_handoff"}

    def prepare_handoff(self, spec: ProjectSpecV1) -> dict[str, Any]:
        beats_summary = [
            {
                "id": b.id,
                "index": b.index,
                "is_hook": b.is_hook,
                "target_duration_ms": b.target_duration_ms,
                "visual_mode": b.visual_mode,
                "display_text": b.display_text,
                "tts_text": b.tts_text,
            }
            for b in spec.beats
        ]
        return {
            "mode": "interactive_handoff",
            "provider_id": self.manifest.id,
            "schema_version": spec.schema_version,
            "project_id": spec.project_meta.id,
            "title": spec.project_meta.title,
            "lang": spec.project_meta.lang,
            "duration_band": spec.project_meta.duration_band,
            "beat_count": len(spec.beats),
            "hook_variant_count": len(spec.hook_variants),
            "total_target_duration_ms": spec.total_target_duration_ms(),
            "beats": beats_summary,
        }


class ManualEditorDirector:
    """Provides direct deterministic beat-table editing handoff without external prompts."""

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="manual_editor",
            kind=PluginKind.DIRECTOR,
            name="Manual Beat Editor Director",
            version="1.0.0",
            enabled=True,
            priority=20,
            ram_budget_mb=16,
            requires_network=False,
            requires_subprocess=False,
            capabilities=["direct_json_edit", "beat_table", "fa", "en"],
            description="Zero-LLM manual script & beat editor handoff provider.",
        )

    def healthcheck(self) -> dict[str, Any]:
        return {"ok": True, "mode": "manual_editor"}

    def prepare_handoff(self, spec: ProjectSpecV1) -> dict[str, Any]:
        return {
            "mode": "manual_editor",
            "provider_id": self.manifest.id,
            "project_id": spec.project_meta.id,
            "title": spec.project_meta.title,
            "lang": spec.project_meta.lang,
            "editable_beats": [b.model_dump() for b in spec.beats],
            "overlay_count": len(spec.custom_overlays),
        }
