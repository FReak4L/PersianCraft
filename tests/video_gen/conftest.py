"""Shared pytest fixtures for the modular video_gen test package."""

from __future__ import annotations

import pytest

from persiancraft.providers.video_gen.config import OVERRIDE_ENV_VAR


@pytest.fixture(autouse=True)
def _isolate_systemd_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent host systemd credentials or provider overrides from polluting test runs."""
    monkeypatch.delenv("CREDENTIALS_DIRECTORY", raising=False)
    monkeypatch.delenv(OVERRIDE_ENV_VAR, raising=False)
