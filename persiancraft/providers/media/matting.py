"""RAM-tiered local CPU ONNX subject matting provider (zero PyTorch, unrestricted)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from persiancraft.core.domain import PluginKind, PluginManifest
from persiancraft.providers.media.adapters import _has_unsafe_path, _safe_extension
from persiancraft.providers.voice.local_fallbacks import create_onnx_session_options

ALLOWED_MATTING_MODELS: dict[str, dict[str, Any]] = {
    "modnet": {
        "size_mb": 26,
        "onnx_repo": "onnx-community/modnet-webnn",
        "weight_file": "modnet_photographic_portrait_matting.onnx",
        "license": "Apache-2.0",
        "commercial_safe": True,
        "min_profile": "4gb_safe",
        "min_free_ram_gib": 0.0,
        "requires_subprocess": False,
        "input_size": 512,
        "norm_mean": (0.5, 0.5, 0.5),
        "norm_std": (0.5, 0.5, 0.5),
    },
    "birefnet-general-lite": {
        "size_mb": 181,
        "onnx_repo": "AssetFurnace/birefnet-lite-onnx",
        "weight_file": "birefnet-general-lite.onnx",
        "min_ort_version": "1.20",
        "opset": 19,
        "native_deform_conv": True,
        "license": "MIT",
        "commercial_safe": True,
        "min_profile": "6gb_studio",
        "min_free_ram_gib": 2.5,
        "requires_subprocess": True,
        "input_size": 1024,
        "norm_mean": (0.485, 0.456, 0.406),
        "norm_std": (0.229, 0.224, 0.225),
    },
    "ben2": {
        "size_mb": 223,
        "onnx_repo": "PramaLLC/BEN2",
        "weight_file": "BEN2_Base.onnx",
        "license": "MIT",
        "commercial_safe": True,
        "min_profile": "6gb_studio",
        "min_free_ram_gib": 2.5,
        "requires_subprocess": True,
        "input_size": 1024,
        "norm_mean": (0.485, 0.456, 0.406),
        "norm_std": (0.229, 0.224, 0.225),
    },
    "rmbg-2.0": {
        "size_mb": 350,
        "onnx_repo": "yamura4/RMBG-2.0-ONNX",
        "weight_file": "model_int8.onnx",
        "license": "BRIA-RMBG-2.0-NonCommercial",
        "commercial_safe": False,
        "min_profile": "6gb_studio",
        "min_free_ram_gib": 3.5,
        "requires_subprocess": True,
        "input_size": 1024,
        "norm_mean": (0.485, 0.456, 0.406),
        "norm_std": (0.229, 0.224, 0.225),
    },
}

MATTING_MODEL_ALIASES: dict[str, str] = {
    "bria-rmbg-2.0": "rmbg-2.0",
}

# Empty compatibility export for persiancraft/providers/media/__init__.py (zero artificial blocks).
BLOCKED_MATTING_MODELS: dict[str, str] = {}

_HEAVY_RAM_MODELS = frozenset({"ben2", "birefnet-general-lite", "rmbg-2.0"})
_VALID_PROFILES = frozenset({"4gb_safe", "6gb_studio"})
_PROC_MEMINFO_PATH = Path("/proc/meminfo")


def resolve_matting_model_id(raw_model: str) -> str:
    """Normalize a matting model identifier and resolve supported aliases."""
    normalized = raw_model.strip().lower()
    return MATTING_MODEL_ALIASES.get(normalized, normalized)


def _detect_available_ram_gib(meminfo_path: Path = _PROC_MEMINFO_PATH) -> float:
    """Measure live host MemAvailable in GiB from /proc/meminfo; fail closed to 0.0."""
    try:
        with Path(meminfo_path).open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line.startswith("MemAvailable:"):
                    continue
                parts = line.split(":", 1)[1].strip().split()
                if parts and parts[0].isdigit():
                    return int(parts[0]) / (1024.0 * 1024.0)
                return 0.0
    except OSError:
        return 0.0
    return 0.0


def _validate_ram_gib(value: Any, *, field_name: str, min_val: float, max_val: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric) or not (min_val <= numeric <= max_val):
        raise ValueError(
            f"{field_name}={value!r} out of bounds; expected {min_val} <= {field_name} <= {max_val}"
        )
    return numeric


class CommercialMattingProvider:
    """RAM-tiered CPU-only ONNX matting model selector gated solely on technical safety."""

    ALLOWED_MATTING_MODELS = ALLOWED_MATTING_MODELS
    MATTING_MODEL_ALIASES = MATTING_MODEL_ALIASES
    BLOCKED_MATTING_MODELS = BLOCKED_MATTING_MODELS
    _ALLOWED_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp"})

    def __init__(self, *, allow_unrestricted_licenses: bool = True) -> None:
        self.allow_unrestricted_licenses = bool(allow_unrestricted_licenses)
        self.manifest = PluginManifest(
            id="commercial_matting",
            kind=PluginKind.MEDIA,
            name="RAM-Tiered Local ONNX Subject Matting Provider",
            version="2.0.0",
            enabled=True,
            priority=25,
            ram_budget_mb=256,
            requires_network=False,
            requires_subprocess=True,
            capabilities=[
                "matting",
                "modnet",
                "birefnet_general_lite",
                "ben2",
                "rmbg_2_0",
                "ram_tiered_selection",
                "onnx_cpu_mem_arena_disabled",
            ],
            config={
                "default_4gb_model": "modnet",
                "default_6gb_model": "auto",
                "onnx_cpu_mem_arena": False,
                "onnx_mem_pattern": False,
                "commercial_safe": True,
                "license": "Apache-2.0/MIT/Unrestricted",
            },
            description=(
                "RAM-tiered CPU-only ONNX matting (MODNet, BiRefNet-lite, BEN2, RMBG-2.0 INT8)."
            ),
        )

    def healthcheck(self) -> dict[str, Any]:
        blocked = (
            []
            if self.allow_unrestricted_licenses
            else sorted(
                mid
                for mid, meta in self.ALLOWED_MATTING_MODELS.items()
                if not bool(meta.get("commercial_safe", True))
            )
        )
        return {
            "ok": True,
            "allowed_models": sorted(self.ALLOWED_MATTING_MODELS),
            "aliases": dict(self.MATTING_MODEL_ALIASES),
            "blocked_models": blocked,
            "allow_unrestricted_licenses": self.allow_unrestricted_licenses,
            "onnx_cpu_mem_arena": False,
            "onnx_mem_pattern": False,
        }

    def _validate_license_policy(
        self,
        chosen: str,
        *,
        allow_unrestricted_licenses: bool,
    ) -> None:
        """Enforce restrictive commercial-only mode when allow_unrestricted_licenses=False."""
        meta = self.ALLOWED_MATTING_MODELS[chosen]
        if not allow_unrestricted_licenses and not bool(meta.get("commercial_safe", True)):
            raise ValueError(
                f"Model '{chosen}' ({meta['license']}) is non-commercial and blocked when "
                "allow_unrestricted_licenses=False; pass allow_unrestricted_licenses=True or "
                "use a commercial-safe model ('modnet', 'birefnet-general-lite', 'ben2')"
            )

    def _validate_technical_ram_gate(
        self,
        chosen: str,
        *,
        runtime_profile: str,
        allow_4gb_override: bool,
        effective_ram_gib: float,
        min_rmbg_ram: float,
    ) -> float:
        """Enforce technical profile & live free RAM ceilings (zero license blocks)."""
        meta = self.ALLOWED_MATTING_MODELS[chosen]
        size_mb = int(meta.get("size_mb", 0))
        required_ram = (
            min_rmbg_ram if chosen == "rmbg-2.0" else float(meta["min_free_ram_gib"])
        )
        is_heavy = (
            chosen in _HEAVY_RAM_MODELS
            or size_mb > 150
            or bool(meta.get("requires_subprocess", False))
        )
        if is_heavy:
            if runtime_profile == "4gb_safe" and not allow_4gb_override:
                raise ValueError(
                    f"Model '{chosen}' ({size_mb} MB) is rejected on '4gb_safe' profile "
                    f"unless allow_4gb_override=True and available RAM >= {required_ram:.2f} GiB; "
                    "use 'modnet' (26 MB) instead"
                )
            if effective_ram_gib < required_ram:
                code = "ram_insufficient_for_rmbg" if chosen == "rmbg-2.0" else "ram_insufficient"
                raise ValueError(
                    f"{code}: Model '{chosen}' (~{size_mb} MB weights) "
                    f"requires >= {required_ram:.2f} GiB free RAM "
                    f"(profile='{runtime_profile}', available={effective_ram_gib:.2f} GiB)"
                )
        return required_ram

    def select_model(
        self,
        runtime_profile: str = "4gb_safe",
        requested_model: str | None = None,
        *,
        allow_4gb_override: bool = False,
        allow_unrestricted_licenses: bool | None = None,
        available_ram_gib: float | None = None,
        bria_min_free_ram_gib: float = 3.5,
    ) -> dict[str, Any]:
        """Select a CPU ONNX matting model honoring RAM ceilings & explicit license restriction."""
        eff_unrestricted = (
            self.allow_unrestricted_licenses
            if allow_unrestricted_licenses is None
            else bool(allow_unrestricted_licenses)
        )
        if runtime_profile not in _VALID_PROFILES:
            raise ValueError(
                f"Unsupported runtime_profile {runtime_profile!r}; "
                f"expected one of {sorted(_VALID_PROFILES)}"
            )

        min_rmbg_ram = _validate_ram_gib(
            bria_min_free_ram_gib,
            field_name="bria_min_free_ram_gib",
            min_val=1.0,
            max_val=64.0,
        )

        if available_ram_gib is not None:
            effective_ram_gib = _validate_ram_gib(
                available_ram_gib,
                field_name="available_ram_gib",
                min_val=0.0,
                max_val=1024.0,
            )
        else:
            effective_ram_gib = _detect_available_ram_gib()

        if requested_model is None:
            if runtime_profile == "4gb_safe":
                raw_4gb = str(self.manifest.config.get("default_4gb_model") or "modnet")
                chosen = resolve_matting_model_id(raw_4gb)
                if chosen not in self.ALLOWED_MATTING_MODELS:
                    raise ValueError(
                        f"Unknown matting model {raw_4gb!r}; "
                        f"allowed: {sorted(self.ALLOWED_MATTING_MODELS)}"
                    )
                self._validate_license_policy(
                    chosen, allow_unrestricted_licenses=eff_unrestricted
                )
                effective_min_ram = self._validate_technical_ram_gate(
                    chosen,
                    runtime_profile=runtime_profile,
                    allow_4gb_override=allow_4gb_override,
                    effective_ram_gib=effective_ram_gib,
                    min_rmbg_ram=min_rmbg_ram,
                )
            else:
                raw_6gb = str(self.manifest.config.get("default_6gb_model") or "auto").strip()
                norm_6gb = resolve_matting_model_id(raw_6gb) if raw_6gb else "auto"
                if norm_6gb != "auto" and norm_6gb not in self.ALLOWED_MATTING_MODELS:
                    raise ValueError(
                        f"Unknown matting model {raw_6gb!r}; "
                        f"allowed: {sorted(self.ALLOWED_MATTING_MODELS)}"
                    )
                if norm_6gb != "auto":
                    chosen = norm_6gb
                    self._validate_license_policy(
                        chosen, allow_unrestricted_licenses=eff_unrestricted
                    )
                    effective_min_ram = self._validate_technical_ram_gate(
                        chosen,
                        runtime_profile=runtime_profile,
                        allow_4gb_override=allow_4gb_override,
                        effective_ram_gib=effective_ram_gib,
                        min_rmbg_ram=min_rmbg_ram,
                    )
                else:
                    if eff_unrestricted and effective_ram_gib >= min_rmbg_ram:
                        chosen = "rmbg-2.0"
                    elif effective_ram_gib >= 2.5:
                        chosen = "birefnet-general-lite"
                    else:
                        chosen = "modnet"
                    effective_min_ram = (
                        min_rmbg_ram
                        if chosen == "rmbg-2.0"
                        else float(self.ALLOWED_MATTING_MODELS[chosen]["min_free_ram_gib"])
                    )
        else:
            chosen = resolve_matting_model_id(requested_model)
            if chosen not in self.ALLOWED_MATTING_MODELS:
                raise ValueError(
                    f"Unknown matting model {requested_model!r}; "
                    f"allowed: {sorted(self.ALLOWED_MATTING_MODELS)}"
                )
            self._validate_license_policy(chosen, allow_unrestricted_licenses=eff_unrestricted)
            effective_min_ram = self._validate_technical_ram_gate(
                chosen,
                runtime_profile=runtime_profile,
                allow_4gb_override=allow_4gb_override,
                effective_ram_gib=effective_ram_gib,
                min_rmbg_ram=min_rmbg_ram,
            )

        meta = dict(self.ALLOWED_MATTING_MODELS[chosen])
        return {
            "model_id": chosen,
            "runtime_profile": runtime_profile,
            "onnx_cpu_mem_arena": False,
            "onnx_mem_pattern": False,
            **meta,
            "min_free_ram_gib": effective_min_ram,
        }

    def build_onnx_session_options(self, ort_module: Any = None) -> Any:
        """Create ONNX SessionOptions enforcing enable_cpu_mem_arena=False & mem_pattern=False."""
        return create_onnx_session_options(ort_module=ort_module)

    def validate_asset(
        self,
        asset_ref: str,
        metadata: dict[str, Any],
        *,
        allow_unrestricted_licenses: bool | None = None,
    ) -> dict[str, Any]:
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
        available_ram_gib = metadata.get("available_ram_gib")
        bria_min_free_ram_gib = metadata.get("bria_min_free_ram_gib", 3.5)
        selected: dict[str, Any] | None = None
        if requested_model is not None:
            try:
                selected = self.select_model(
                    runtime_profile=profile,
                    requested_model=str(requested_model),
                    allow_4gb_override=allow_override,
                    allow_unrestricted_licenses=allow_unrestricted_licenses,
                    available_ram_gib=available_ram_gib,
                    bria_min_free_ram_gib=bria_min_free_ram_gib,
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
