"""Runtime settings with systemd LoadCredentialEncrypted support and zero-leak secrets."""

from __future__ import annotations

import ipaddress
import os
import re
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AliasChoices, Field, PrivateAttr, SecretStr, field_validator, model_validator
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    NoDecode,
    PydanticBaseSettingsSource,
    SecretsSettingsSource,
    SettingsConfigDict,
)
from pydantic_settings.sources import ENV_FILE_SENTINEL

_CREDENTIAL_NAME_RE = re.compile(r"^[a-z0-9_]+$")

_PROVIDER_API_KEY_FIELDS: dict[str, str] = {
    "fal": "fal_api_key",
    "wavespeed": "wavespeed_api_key",
    "higgsfield": "higgsfield_api_key",
    "runpod_comfy": "runpod_comfy_api_key",
}

_PROVIDER_DEFAULT_ENV_ALIASES: dict[str, frozenset[str]] = {
    "fal": frozenset({"PERSIANCRAFT_FAL_API_KEY", "fal_api_key", "FAL_KEY"}),
    "wavespeed": frozenset(
        {"PERSIANCRAFT_WAVESPEED_API_KEY", "wavespeed_api_key", "WAVESPEED_API_KEY"}
    ),
    "higgsfield": frozenset(
        {"PERSIANCRAFT_HIGGSFIELD_API_KEY", "higgsfield_api_key", "HIGGSFIELD_API_KEY"}
    ),
    "runpod_comfy": frozenset(
        {"PERSIANCRAFT_RUNPOD_COMFY_API_KEY", "runpod_comfy_api_key", "RUNPOD_API_KEY"}
    ),
}


def _dotenv_disabled_by_env() -> bool:
    return os.environ.get("PERSIANCRAFT_DISABLE_DOTENV", "").strip().lower() in {
        "1",
        "true",
        "yes",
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

    _resolved_env_file: Any = PrivateAttr(default=None)

    def __init__(self, *args: Any, _env_file: Any = ENV_FILE_SENTINEL, **values: Any) -> None:
        effective_env_file = _env_file
        if effective_env_file is ENV_FILE_SENTINEL and _dotenv_disabled_by_env():
            effective_env_file = None
        try:
            super().__init__(*args, _env_file=effective_env_file, **values)
            self._resolved_env_file = (
                self.model_config.get("env_file")
                if effective_env_file is ENV_FILE_SENTINEL
                else effective_env_file
            )
        except PermissionError:
            if effective_env_file is not ENV_FILE_SENTINEL:
                raise
            # Systemd units mask legacy /opt/persiancraft/.env via InaccessiblePaths;
            # retry cleanly without opening .env so env & LoadCredentialEncrypted take effect.
            super().__init__(*args, _env_file=None, **values)
            self._resolved_env_file = None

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
    trusted_proxy_cidrs: Annotated[tuple[str, ...], NoDecode] = ()
    max_http_body_bytes: int = Field(
        default=16 * 1024 * 1024,
        ge=1024,
        le=100 * 1024 * 1024,
    )

    # ElevenLabs credentials (loaded via systemd LoadCredentialEncrypted first, then env/.env)
    elevenlabs_api_key: SecretStr | None = None
    elevenlabs_oauth_token_path: Path | None = None
    elevenlabs_base_url: str = "https://api.elevenlabs.io"

    # Video-Gen provider API keys (systemd cred > init > PERSIANCRAFT_* env > native env > .env)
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
    max_psi_memory_avg10: float = Field(default=20.0, ge=0.0, le=100.0, allow_inf_nan=False)
    video_cas_max_total_bytes: int = Field(default=2 * 1024 * 1024 * 1024, ge=0)

    # License policy (unrestricted by default; execution gated solely on technical safety)
    unrestricted_licenses: bool = True

    @field_validator("trusted_proxy_cidrs", mode="before")
    @classmethod
    def _validate_trusted_proxy_cidrs(cls, value: Any) -> tuple[str, ...]:
        if value is None or value == "":
            return ()
        raw_items: list[str]
        if isinstance(value, str):
            raw_items = [part.strip() for part in value.split(",") if part.strip()]
        elif isinstance(value, (list, tuple, set, frozenset)):
            raw_items = [str(part).strip() for part in value if str(part).strip()]
        else:
            raise ValueError("trusted_proxy_cidrs must be a CIDR string or sequence of CIDRs")
        normalized: list[str] = []
        for item in raw_items:
            net = ipaddress.ip_network(item, strict=False)
            normalized.append(str(net))
        return tuple(normalized)

    def parsed_trusted_proxy_networks(
        self,
    ) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
        """Return parsed trusted reverse-proxy CIDR networks (empty = fail-closed)."""
        return tuple(ipaddress.ip_network(cidr, strict=False) for cidr in self.trusted_proxy_cidrs)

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

    def _read_custom_dotenv_var(self, var_name: str) -> str | None:
        env_file = self._resolved_env_file
        if not env_file:
            return None
        try:
            source = DotEnvSettingsSource(
                self.__class__,
                env_file=env_file,
                env_file_encoding="utf-8",
            )
        except (OSError, PermissionError):
            return None
        raw = source.env_vars.get(var_name)
        if raw is None:
            raw = source.env_vars.get(var_name.lower())
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
        return None

    def get_provider_api_key(
        self,
        provider_id: str,
        env_var: str | None = None,
    ) -> str | None:
        """Resolve a video-provider key (systemd cred > custom env_var / typed Settings > .env)."""
        normalized_id = provider_id.strip().lower()
        cred_val = _read_systemd_credential(f"{normalized_id}_api_key")
        if cred_val:
            return cred_val

        clean_env = env_var.strip() if isinstance(env_var, str) and env_var.strip() else None
        default_aliases = _PROVIDER_DEFAULT_ENV_ALIASES.get(normalized_id, frozenset())
        is_custom_env = clean_env is not None and clean_env not in default_aliases

        if is_custom_env and clean_env is not None:
            custom_cred = _read_systemd_credential(clean_env.lower())
            if custom_cred:
                return custom_cred
            env_val = os.environ.get(clean_env)
            if isinstance(env_val, str) and env_val.strip():
                return env_val.strip()
            dotenv_val = self._read_custom_dotenv_var(clean_env)
            if dotenv_val:
                return dotenv_val

        field_name = _PROVIDER_API_KEY_FIELDS.get(normalized_id)
        if field_name is not None:
            secret_val = getattr(self, field_name, None)
            if isinstance(secret_val, SecretStr):
                cleaned = secret_val.get_secret_value().strip()
                return cleaned or None
            return None
        return None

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
