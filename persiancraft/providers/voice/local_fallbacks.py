"""Offline & zero-credit local VoiceProviders (preview, human mic, Day-31 Persian, EN MLA)."""

from __future__ import annotations

from typing import Any

from persiancraft.core.domain import PluginKind, PluginManifest


class TinyAvaPreviewProvider:
    """Zero-credit local Persian preview voice with ResourceGovernor eviction support."""

    def __init__(self) -> None:
        self._loaded: bool = False
        self.manifest = PluginManifest(
            id="tiny_ava_v2",
            kind=PluginKind.VOICE,
            name="Tiny Ava v2 Local Preview",
            version="1.0.0",
            enabled=True,
            priority=50,
            ram_budget_mb=220,
            requires_network=False,
            requires_subprocess=False,
            capabilities=["fa", "local_preview", "zero_credit", "evictable"],
            config={"warm_idle_evict": True},
            description="Ultra-fast 0-credit Persian preview voice; evictable by ResourceGovernor.",
        )

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> dict[str, Any]:
        self._loaded = True
        return {"loaded": True, "provider_id": self.manifest.id}

    def evict(self) -> dict[str, Any]:
        """Evict warm preview weights from RAM when ResourceGovernor needs headroom."""
        was_loaded = self._loaded
        self._loaded = False
        return {
            "evicted": True,
            "was_loaded": was_loaded,
            "freed_budget_mb": self.manifest.ram_budget_mb if was_loaded else 0,
            "provider_id": self.manifest.id,
        }

    def healthcheck(self) -> dict[str, Any]:
        return {
            "ok": True,
            "loaded": self._loaded,
            "ram_budget_mb": self.manifest.ram_budget_mb,
            "credit_cost": 0,
        }

    def estimate_credits(self, text: str, model_id: str, promo_mult: float = 1.0) -> int:
        _ = (text, model_id, promo_mult)
        return 0


class HumanDeepFilterProvider:
    """Offline human microphone cleanup pipeline using DeepFilterNet3 (0 cloud credits)."""

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="human_deepfilter",
            kind=PluginKind.VOICE,
            name="Human Mic + DeepFilterNet3",
            version="1.0.0",
            enabled=True,
            priority=30,
            ram_budget_mb=110,
            requires_network=False,
            requires_subprocess=False,
            capabilities=["fa", "en", "human_mic", "deepfilternet3", "zero_credit"],
            config={"attenuation_limit_db": 18},
            description="Creator-recorded voice denoised locally with DeepFilterNet3.",
        )

    def healthcheck(self) -> dict[str, Any]:
        return {"ok": True, "ram_budget_mb": self.manifest.ram_budget_mb, "credit_cost": 0}

    def estimate_credits(self, text: str, model_id: str, promo_mult: float = 1.0) -> int:
        _ = (text, model_id, promo_mult)
        return 0


class Ava82mFallbackProvider:
    """Offline Day-31 Persian neural TTS fallback (0 cloud credits, subprocess isolated)."""

    def __init__(self) -> None:
        self._loaded: bool = False
        self.manifest = PluginManifest(
            id="ava_82m",
            kind=PluginKind.VOICE,
            name="Ava 82M Persian Offline Fallback",
            version="1.0.0",
            enabled=True,
            priority=40,
            ram_budget_mb=1500,
            requires_network=False,
            requires_subprocess=True,
            capabilities=["fa", "local_tts", "day31_fallback", "zero_credit"],
            config={"role": "day31_persian_fallback"},
            description="Offline Day-31 Persian TTS fallback running in isolated subprocess.",
        )

    def evict(self) -> dict[str, Any]:
        was_loaded = self._loaded
        self._loaded = False
        return {
            "evicted": True,
            "was_loaded": was_loaded,
            "freed_budget_mb": self.manifest.ram_budget_mb if was_loaded else 0,
            "provider_id": self.manifest.id,
        }

    def healthcheck(self) -> dict[str, Any]:
        return {
            "ok": True,
            "loaded": self._loaded,
            "ram_budget_mb": self.manifest.ram_budget_mb,
            "credit_cost": 0,
        }

    def estimate_credits(self, text: str, model_id: str, promo_mult: float = 1.0) -> int:
        _ = (text, model_id, promo_mult)
        return 0


class Kokoro82mEnglishProvider:
    """Offline English Multi-Language Audio (MLA) neural TTS provider (0 cloud credits)."""

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="kokoro_82m",
            kind=PluginKind.VOICE,
            name="Kokoro 82M English MLA",
            version="1.0.0",
            enabled=True,
            priority=60,
            ram_budget_mb=420,
            requires_network=False,
            requires_subprocess=False,
            capabilities=["en", "local_tts", "mla", "zero_credit"],
            config={"default_voice": "af_heart"},
            description="Local English neural TTS provider for EN MLA track generation.",
        )

    def healthcheck(self) -> dict[str, Any]:
        return {"ok": True, "ram_budget_mb": self.manifest.ram_budget_mb, "credit_cost": 0}

    def estimate_credits(self, text: str, model_id: str, promo_mult: float = 1.0) -> int:
        _ = (text, model_id, promo_mult)
        return 0
