"""Shared pytest fixtures for the modular video_gen test package."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_systemd_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent host systemd CREDENTIALS_DIRECTORY from overriding test provider keys."""
    monkeypatch.delenv("CREDENTIALS_DIRECTORY", raising=False)
