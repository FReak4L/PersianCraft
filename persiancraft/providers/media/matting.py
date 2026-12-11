"""Commercial-safe ONNX foreground matting provider (MODNet Apache-2.0 & BiRefNet-lite MIT)."""

from __future__ import annotations

from typing import Any

from persiancraft.core.domain import PluginKind, PluginManifest
from persiancraft.providers.media.adapters import _has_unsafe_path, _safe_extension
from persiancraft.providers.voice.local_fallbacks import create_onnx_session_options

ALLOWED_MATTING_MODELS: dict[str, dict[str, Any]] = {
    "modnet": {
        "size_mb": 26,
        "license": "Apache-2.0",
        "commercial_safe": True,
        "min_profile": "4gb_safe",
    },
    "birefnet-general-lite": {
        "size_mb": 214,
        "license": "MIT",
        "commercial_safe": True,
        "min_profile": "6gb_studio",
    },
}

BLOCKED_MATTING_MODELS: dict[str, str] = {
    "bria-rmbg-2.0": "Non-commercial license (1.02 GB); blocked from commercial use",
}

_VALID_PROFILES = frozenset({"4gb_safe", "6gb_studio"})


class CommercialMattingProvider:
    """Commercial-safe ONNX matting model selector enforcing license and RAM profile guards."""

    ALLOWED_MATTING_MODELS = ALLOWED_MATTING_MODELS
    BLOCKED_MATTING_MODELS = BLOCKED_MATTING_MODELS
    _ALLOWED_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp"})

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="commercial_matting",
            kind=PluginKind.MEDIA,
            name="Commercial-Safe Subject Matting Provider",
            version="1.0.0",
            enabled=True,
            priority=25,
            ram_budget_mb=256,
            requires_network=False,
            requires_subprocess=True,
            capabilities=[
                "matting",
                "modnet",
                "birefnet_general_lite",
                "commercial_safe",
                "onnx_cpu_mem_arena_disabled",
            ],
            config={
                "default_4gb_model": "modnet",
                "default_6gb_model": "birefnet-general-lite",
                "onnx_cpu_mem_arena": False,
                "commercial_safe": True,
                "license": "Apache-2.0/MIT",
            },
            description="Commercial-safe ONNX matting (MODNet Apache-2.0 & BiRefNet-lite MIT).",
        )

    def healthcheck(self) -> dict[str, Any]:
        return {
            "ok": True,
            "commercial_safe": True,
            "allowed_models": sorted(self.ALLOWED_MATTING_MODELS),
            "blocked_models": sorted(self.BLOCKED_MATTING_MODELS),
            "onnx_cpu_mem_arena": False,
        }

    def select_model(
        self,
        runtime_profile: str = "4gb_safe",
        requested_model: str | None = None,
        *,
        allow_4gb_override: bool = False,
    ) -> dict[str, Any]:
        """Select a commercial-safe matting model respecting runtime RAM profile constraints."""
        if runtime_profile not in _VALID_PROFILES:
            raise ValueError(
                f"Unsupported runtime_profile {runtime_profile!r}; "
                f"expected one of {sorted(_VALID_PROFILES)}"
            )

        if requested_model is None:
            cfg_key = "default_4gb_model" if runtime_profile == "4gb_safe" else "default_6gb_model"
            fallback_default = (
                "modnet" if runtime_profile == "4gb_safe" else "birefnet-general-lite"
            )
            candidate_raw = str(self.manifest.config.get(cfg_key) or fallback_default)
        else:
            candidate_raw = requested_model

        normalized = candidate_raw.strip().lower()
        if normalized in self.BLOCKED_MATTING_MODELS:
            raise ValueError(
                f"Model '{normalized}' is blocked: {self.BLOCKED_MATTING_MODELS[normalized]}"
            )
        if normalized.startswith("bria"):
            raise ValueError(
                f"Model '{candidate_raw}' is blocked: BRIA weights are non-commercial"
            )
        if normalized not in self.ALLOWED_MATTING_MODELS:
            raise ValueError(
                f"Unknown or non-commercial matting model {candidate_raw!r}; "
                f"allowed: {sorted(self.ALLOWED_MATTING_MODELS)}"
            )
        chosen = normalized

        if (
            chosen == "birefnet-general-lite"
            and runtime_profile == "4gb_safe"
            and not allow_4gb_override
        ):
            raise ValueError(
                "Model 'birefnet-general-lite' (214 MB) is rejected on '4gb_safe' profile "
                "unless allow_4gb_override=True; use 'modnet' (26 MB) instead"
            )

        return {
            "model_id": chosen,
            "runtime_profile": runtime_profile,
            "onnx_cpu_mem_arena": False,
            **self.ALLOWED_MATTING_MODELS[chosen],
        }

    def build_onnx_session_options(self, ort_module: Any = None) -> Any:
        """Create ONNX SessionOptions enforcing enable_cpu_mem_arena=False."""
        return create_onnx_session_options(ort_module=ort_module)

    def validate_asset(self, asset_ref: str, metadata: dict[str, Any]) -> dict[str, Any]:
        """Validate a matting input image path, extension, and optional requested model."""
        errors: list[str] = []
        if not asset_ref or _has_unsafe_path(asset_ref):
            errors.append("unsafe_or_empty_asset_ref")
        ext = _safe_extension(asset_ref)
        if ext not in self._ALLOWED_EXTS:
            errors.append(f"unsupported_extension:{ext}")

        requested_model = metadata.get("model")
        profile = str(metadata.get("runtime_profile", "4gb_safe"))
        allow_override = bool(metadata.get("allow_4gb_override", False))
        selected: dict[str, Any] | None = None
        if requested_model is not None:
            try:
                selected = self.select_model(
                    runtime_profile=profile,
                    requested_model=str(requested_model),
                    allow_4gb_override=allow_override,
                )
            except ValueError as exc:
                errors.append(f"invalid_matting_model:{exc}")

        return {
            "valid": len(errors) == 0,
            "provider_id": self.manifest.id,
            "asset_ref": asset_ref,
            "selected_model": selected,
            "errors": errors,
        }
