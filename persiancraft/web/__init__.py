"""Standalone RTL Web Admin Shell package for PersianCraft Studio."""

from __future__ import annotations

from pathlib import Path

WEB_DIR: Path = Path(__file__).resolve().parent
STATIC_DIR: Path = WEB_DIR / "static"
INDEX_HTML: Path = WEB_DIR / "index.html"

__all__ = ["INDEX_HTML", "STATIC_DIR", "WEB_DIR"]
