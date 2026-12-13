"""Runtime settings with systemd LoadCredentialEncrypted support and zero-leak secrets."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SecretsSettingsSource,
    SettingsConfigDict,
)

_CREDENTIAL_NAME_RE = re.compile(r"^[a-z0-9_]+$")

_PROVIDER_API_KEY_FIELDS: dict[str, str] = {
    "jenca": "jenca_api_key",
    "fal": "fal_api_key",
    "wavespeed": "wavespeed_api_key",
    "higgsfield": "higgsfield_api_key",
    "runpod_comfy": "runpod_comfy_api_key",
}


class _SystemdCredentialsSettingsSource(SecretsSettingsSource):
    """SecretsSettingsSource wrapper that treats empty/whitespace credential files as unset."""

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        val, key, is_complex = super().get_field_value(field, field_name)
        if isinstance(val, str) and not val.strip():
            return None, key, is_complex
        return val, key, is_complex


def _read_systemd_credential(name: str) -> str | None:
    """Read a secret from $CREDENTIALS_DIRECTORY (systemd LoadCredentialEncrypted) if present."""
    if not isinstance(name, str) or not _CREDENTIAL_NAME_RE.fullmatch(name):
        return None
    cred_dir = os.environ.get("CREDENTIALS_DIRECTORY")
    if not cred_dir:
        return None
    cred_path = Path(cred_dir) / name
    if cred_path.is_file():
        value = cred_path.read_text(encoding="utf-8").strip()
        return value or None
    return None


class Settings(BaseSettings):
    """Application settings loaded from env, optional .env, and systemd credentials."""

    model_config = SettingsConfigDict(
        env_prefix="PERSIANCRAFT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "PersianCraft Studio"
    env: Literal["development", "production", "test"] = "development"
    host: str = "127.0.0.1"
    port: int = 8765

    # Paths (100% isolated inside standalone persiancraft workspace)
    base_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2])
    config_dir: Path | None = None
    data_dir: Path | None = None
    assets_dir: Path | None = None
    backups_dir: Path | None = None

    # Runtime hardware profile ("4gb_safe" current VPS | "6gb_studio" after +2 GiB RAM)
    runtime_profile: Literal["4gb_safe", "6gb_studio"] = "6gb_studio"
    # True in dual-unit systemd API mode where FFmpeg/Chrome run in persiancraft-render
    split_render_worker: bool = False

    # Security & Auth
    session_secret: SecretStr = Field(default_factory=lambda: SecretStr("dev-only-change-me"))
    admin_username: str = "admin"
    admin_password_hash: str = ""
    auth_disabled_in_tests: bool = False

    # ElevenLabs credentials (loaded via systemd LoadCredentialEncrypted first, then env/.env)
    elevenlabs_api_key: SecretStr | None = None
    elevenlabs_oauth_token_path: Path | None = None
    elevenlabs_base_url: str = "https://api.elevenlabs.io"
    elevenlabs_mcp_url: str = "https://api.elevenlabs.io/v1/mcp"
    elevenlabs_mcp_promo_active: bool = False

    # Video-Gen provider API keys (systemd cred > init > PERSIANCRAFT_* env > native env > .env)
    jenca_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "PERSIANCRAFT_JENCA_API_KEY", "jenca_api_key", "JENCA_API_KEY"
        ),
    )
    fal_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("PERSIANCRAFT_FAL_API_KEY", "fal_api_key", "FAL_KEY"),
    )
    wavespeed_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "PERSIANCRAFT_WAVESPEED_API_KEY", "wavespeed_api_key", "WAVESPEED_API_KEY"
        ),
    )
    higgsfield_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "PERSIANCRAFT_HIGGSFIELD_API_KEY", "higgsfield_api_key", "HIGGSFIELD_API_KEY"
        ),
    )
    runpod_comfy_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "PERSIANCRAFT_RUNPOD_COMFY_API_KEY", "runpod_comfy_api_key", "RUNPOD_API_KEY"
        ),
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Precedence: $CREDENTIALS_DIRECTORY (when valid dir) > init > env > .env."""
        _ = file_secret_settings
        sources: list[PydanticBaseSettingsSource] = []
        cred_dir = os.environ.get("CREDENTIALS_DIRECTORY")
        if cred_dir and Path(cred_dir).is_dir():
            sources.append(
                _SystemdCredentialsSettingsSource(
                    settings_cls,
                    secrets_dir=cred_dir,
                    env_prefix="",
                )
            )
        sources.extend([init_settings, env_settings, dotenv_settings])
        return tuple(sources)

    # Credit Governor defaults
    max_chars_per_request: int = 2500
    max_credits_per_job: int = 5000
    daily_credit_cap: int = 15000
    synthesis_kill_switch: bool = False

    # Opt-in AI Video-Gen Credit Governor defaults (zero-migration partitioned spend)
    video_budget_enabled: bool = False
    video_max_credits_per_job: int = 25000
    video_daily_credit_cap: int = 100000
    allow_manifest_cap_override: bool = False

    # Resource Governor defaults
    min_free_disk_gib: float = 2.0
    min_free_ram_mib: int = 400
    birefnet_min_free_ram_gib: float = 2.6
    bria_min_free_ram_gib: float = Field(default=3.5, ge=1.0, le=64.0, allow_inf_nan=False)

    # License policy (strictly commercial-safe by default; opt-in unlocks non-commercial engines)
    unrestricted_licenses: bool = False

    def resolved_config_dir(self) -> Path:
        return self.config_dir or (self.base_dir / "config")

    def resolved_data_dir(self) -> Path:
        return self.data_dir or (self.base_dir / "data")

    def resolved_db_path(self) -> Path:
        return self.resolved_data_dir() / "persiancraft.db"

    def resolved_assets_dir(self) -> Path:
        return self.assets_dir or (self.base_dir / "assets")

    def resolved_cas_dir(self) -> Path:
        return self.resolved_assets_dir() / "audio_cas"

    def resolved_video_cas_dir(self) -> Path:
        return self.resolved_assets_dir() / "video_cas"

    def resolved_uploads_dir(self) -> Path:
        return self.resolved_assets_dir() / "uploads"

    def resolved_backups_dir(self) -> Path:
        return self.backups_dir or (self.base_dir / "backups")

    def get_provider_api_key(
        self,
        provider_id: str,
        env_var: str | None = None,
    ) -> str | None:
        """Resolve a video-provider key from typed Settings fields (cred > init > env > .env)."""
        _ = env_var
        normalized_id = provider_id.strip().lower()
        field_name = _PROVIDER_API_KEY_FIELDS.get(normalized_id)
        if field_name is not None:
            secret_val = getattr(self, field_name, None)
            if isinstance(secret_val, SecretStr):
                cleaned = secret_val.get_secret_value().strip()
                return cleaned or None
            return None
        return _read_systemd_credential(f"{normalized_id}_api_key")

    def get_elevenlabs_api_key(self) -> str | None:
        """Resolve ElevenLabs API key prioritizing systemd LoadCredentialEncrypted."""
        if self.elevenlabs_api_key is not None:
            val = self.elevenlabs_api_key.get_secret_value().strip()
            return val or None
        return None

    def get_session_secret(self) -> str:
        return self.session_secret.get_secret_value().strip()

    def get_admin_password_hash(self) -> str:
        """Resolve admin password hash prioritizing systemd LoadCredentialEncrypted."""
        return self.admin_password_hash.strip()

    @model_validator(mode="after")
    def _validate_production_secrets(self) -> Settings:
        if self.env == "production":
            secret = self.get_session_secret().strip()
            if secret == "dev-only-change-me" or len(secret) < 32:  # noqa: S105
                raise ValueError(
                    "Production environment requires a non-default session_secret "
                    "of at least 32 characters"
                )
        return self
