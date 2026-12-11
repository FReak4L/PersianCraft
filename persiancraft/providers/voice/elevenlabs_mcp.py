"""ElevenLabs Official MCP VoiceProvider (disabled by default until smoke-test verified)."""

from __future__ import annotations

import math
from typing import Any

from persiancraft.core.domain import PluginKind, PluginManifest
from persiancraft.core.settings import Settings


class ElevenLabsMcpVoiceProvider:
    """Official ElevenLabs MCP voice tier using OAuth 2.1 + CIMD (disabled by default)."""

    endpoint: str = "https://api.elevenlabs.io/v1/mcp"
    auth_scheme: str = "oauth2.1+cimd"
    daily_cap: int = 1000
    two_take_warning: bool = True
    fallback_provider: str = "elevenlabs_rest"

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()
        endpoint = self._settings.elevenlabs_mcp_url or self.endpoint
        self.endpoint = endpoint
        self.manifest = PluginManifest(
            id="elevenlabs_mcp",
            kind=PluginKind.VOICE,
            name="ElevenLabs Official MCP Provider",
            version="1.0.0",
            enabled=False,
            priority=20,
            ram_budget_mb=64,
            requires_network=True,
            requires_subprocess=False,
            capabilities=["fa", "en", "mcp_oauth_2_1", "cimd", "promo_capped"],
            config={
                "endpoint": self.endpoint,
                "auth_scheme": self.auth_scheme,
                "daily_cap": self.daily_cap,
                "two_take_warning": self.two_take_warning,
                "fallback_provider": self.fallback_provider,
                "smoke_test_verified": False,
            },
            description=(
                "ElevenLabs OAuth 2.1 + CIMD MCP tier (disabled until live smoke-test verified)."
            ),
        )

    def healthcheck(self) -> dict[str, Any]:
        verified = bool(self.manifest.config.get("smoke_test_verified", False))
        return {
            "ok": bool(self.manifest.enabled and verified),
            "enabled": self.manifest.enabled,
            "smoke_test_verified": verified,
            "endpoint": self.endpoint,
            "auth_scheme": self.auth_scheme,
            "daily_cap": self.daily_cap,
            "two_take_warning": self.two_take_warning,
            "fallback_provider": self.fallback_provider,
            "reason": (
                "ready"
                if (self.manifest.enabled and verified)
                else "disabled_until_smoke_test_verified"
            ),
        }

    def estimate_credits(self, text: str, model_id: str, promo_mult: float = 1.0) -> int:
        _ = model_id
        stripped = text.strip()
        if not stripped:
            return 0
        # Account for two-take warning by returning base estimate; governor tracks daily_cap=1000
        return max(1, math.ceil(len(stripped) * max(0.0, promo_mult)))
