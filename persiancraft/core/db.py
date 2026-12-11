"""SQLite 3 WAL persistence, paired reversible migrations, CRUD helpers, and online backups."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from persiancraft.core.security import redact_value

SCHEMA_VERSION = 2

_V1_MIGRATION_SQL = """
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    title TEXT,
    status TEXT,
    brand_kit_id TEXT,
    ad_campaign_id TEXT,
    spec_json TEXT NOT NULL,
    created_at TEXT,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS brand_kits (
    id TEXT PRIMARY KEY,
    name TEXT,
    spec_json TEXT NOT NULL,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS ad_campaigns (
    id TEXT PRIMARY KEY,
    name TEXT,
    sponsor_name TEXT,
    enabled INTEGER,
    spec_json TEXT NOT NULL,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS overlay_templates (
    id TEXT PRIMARY KEY,
    name TEXT,
    layer_type TEXT,
    spec_json TEXT NOT NULL,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS pron_dict (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    term TEXT UNIQUE NOT NULL,
    rule_type TEXT NOT NULL,
    replacement TEXT NOT NULL,
    alphabet TEXT,
    lang TEXT DEFAULT 'fa',
    notes TEXT,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS media_blobs (
    sha256 TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    path TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    ref_count INTEGER NOT NULL DEFAULT 1,
    pinned INTEGER NOT NULL DEFAULT 0,
    last_used_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS credit_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reservation_id TEXT UNIQUE NOT NULL,
    project_id TEXT,
    block_hash TEXT,
    provider TEXT NOT NULL,
    model_id TEXT NOT NULL,
    est_credits INTEGER NOT NULL,
    actual_credits INTEGER,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS job_steps (
    job_id TEXT NOT NULL,
    step_key TEXT NOT NULL,
    stage TEXT NOT NULL,
    idempotency_key TEXT UNIQUE NOT NULL,
    payload_json TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY(job_id, step_key)
);

CREATE TABLE IF NOT EXISTS analytics_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id TEXT NOT NULL,
    platform TEXT NOT NULL,
    external_id TEXT,
    viewed_vs_swiped_pct REAL,
    avg_pct_viewed REAL,
    retention_curve_json TEXT,
    captured_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS system_flags (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    actor TEXT,
    action TEXT NOT NULL,
    target TEXT,
    detail_json TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_credit_ledger_status_created
    ON credit_ledger(status, created_at);
CREATE INDEX IF NOT EXISTS idx_credit_ledger_project_status
    ON credit_ledger(project_id, status);
CREATE INDEX IF NOT EXISTS idx_media_blobs_pinned_used
    ON media_blobs(pinned, last_used_at);
CREATE INDEX IF NOT EXISTS idx_analytics_project_captured
    ON analytics_snapshots(project_id, captured_at);
"""

_V2_MIGRATION_SQL = """
CREATE TABLE IF NOT EXISTS disclosure_records (
    project_id TEXT PRIMARY KEY,
    youtube_contains_synthetic_media INTEGER NOT NULL,
    c2pa_applied INTEGER NOT NULL DEFAULT 0,
    eu_ai_act_art50 INTEGER NOT NULL DEFAULT 0,
    external_video_id TEXT,
    submitted_at TEXT,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_disclosure_records_updated
    ON disclosure_records(updated_at);
"""

_MIGRATIONS: tuple[tuple[int, str, str], ...] = (
    (1, "v1_initial_schema", _V1_MIGRATION_SQL),
    (2, "v2_disclosure_records", _V2_MIGRATION_SQL),
)

_PAIRED_MIGRATION_RE = re.compile(r"^(\d{4})_([A-Za-z0-9_-]+)\.(up|undo)\.sql$")


def _split_sql_statements(sql: str) -> list[str]:
    """Split SQL script into individual statements respecting quotes and line comments."""
    statements: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        if not in_single and not in_double and ch == "-" and nxt == "-":
            while i < n and sql[i] != "\n":
                i += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
        elif ch == ";" and not in_single and not in_double:
            stmt = "".join(buf).strip()
            if stmt:
                statements.append(stmt)
            buf.clear()
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        statements.append(tail)
    return statements


def discover_paired_migrations(migrations_dir: Path) -> list[dict[str, Any]]:
    """Discover and validate paired NNNN_name.up.sql / NNNN_name.undo.sql migrations."""
    root = Path(migrations_dir)
    if not root.is_dir():
        raise ValueError(f"Migrations directory does not exist: {root}")

    up_files: dict[tuple[int, str], Path] = {}
    undo_files: dict[tuple[int, str], Path] = {}
    versions_seen: dict[int, str] = {}

    for path in sorted(root.iterdir()):
        if not path.is_file() or not path.name.endswith(".sql"):
            continue
        match = _PAIRED_MIGRATION_RE.match(path.name)
        if not match:
            raise ValueError(f"Invalid paired migration filename: {path.name}")
        version = int(match.group(1))
        name = match.group(2)
        direction = match.group(3)
        if version in versions_seen and versions_seen[version] != name:
            raise ValueError(
                f"Conflicting migration names for version {version:04d}: "
                f"{versions_seen[version]} vs {name}"
            )
        versions_seen[version] = name
        key = (version, name)
        if direction == "up":
            up_files[key] = path
        else:
            undo_files[key] = path

    for key, up_path in sorted(up_files.items()):
        if key not in undo_files:
            raise ValueError(
                f"Paired migration error: '{up_path.name}' is missing matching .undo.sql"
            )

    for key, undo_path in sorted(undo_files.items()):
        if key not in up_files:
            raise ValueError(
                f"Paired migration error: '{undo_path.name}' is missing matching .up.sql"
            )

    return [
        {
            "version": version,
            "name": name,
            "up_path": up_files[(version, name)],
            "undo_path": undo_files[(version, name)],
        }
        for (version, name) in sorted(up_files.keys())
    ]


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(UTC).isoformat()


class Database:
    """WAL-enabled SQLite 3 persistence layer with forward-only migrations and online backups."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._apply_migrations()

    def connect(self) -> sqlite3.Connection:
        """Open a configured SQLite connection in explicit-transaction mode."""
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=5.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    @contextmanager
    def transaction(self, *, immediate: bool = False) -> Generator[sqlite3.Connection]:
        """Context manager executing SQL inside a DEFERRED or IMMEDIATE transaction."""
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
            yield conn
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _apply_migrations(self) -> None:
        with self.transaction(immediate=True) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                )
                """
            )
            rows = conn.execute("SELECT version FROM schema_migrations").fetchall()
            applied = {int(r["version"]) for r in rows}

            for version, name, sql in _MIGRATIONS:
                if version in applied:
                    continue
                for stmt in _split_sql_statements(sql):
                    conn.execute(stmt)
                conn.execute(
                    "INSERT INTO schema_migrations(version, name, applied_at) VALUES (?, ?, ?)",
                    (version, name, utc_now_iso()),
                )

            max_row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS v FROM schema_migrations"
            ).fetchone()
            max_ver = int(max_row["v"]) if max_row else 0
            conn.execute(f"PRAGMA user_version = {max_ver};")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS revoked_tokens (
                    nonce TEXT PRIMARY KEY,
                    expires_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_revoked_tokens_expires
                    ON revoked_tokens(expires_at)
                """
            )

    @staticmethod
    def discover_paired_migrations(migrations_dir: Path) -> list[dict[str, Any]]:
        """Validate and return all paired .up.sql/.undo.sql migrations in `migrations_dir`."""
        return discover_paired_migrations(migrations_dir)

    def apply_paired_migration(self, version: int, migrations_dir: Path) -> dict[str, Any]:
        """Apply a validated paired migration inside BEGIN IMMEDIATE and update user_version."""
        if not isinstance(version, int) or version < 1:
            raise ValueError("version must be a positive integer")
        entries = discover_paired_migrations(migrations_dir)
        target = next((e for e in entries if e["version"] == version), None)
        if target is None:
            raise ValueError(f"Migration version {version} not found in {migrations_dir}")

        sql = Path(target["up_path"]).read_text(encoding="utf-8")
        with self.transaction(immediate=True) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                )
                """
            )
            for stmt in _split_sql_statements(sql):
                conn.execute(stmt)
            conn.execute(
                "INSERT OR REPLACE INTO schema_migrations(version, name, applied_at) "
                "VALUES (?, ?, ?)",
                (version, target["name"], utc_now_iso()),
            )
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS v FROM schema_migrations"
            ).fetchone()
            new_ver = int(row["v"]) if row else version
            conn.execute(f"PRAGMA user_version = {new_ver};")

        return {
            "action": "apply",
            "version": version,
            "name": target["name"],
            "user_version": new_ver,
            "applied": True,
        }

    def rollback_paired_migration(self, version: int, migrations_dir: Path) -> dict[str, Any]:
        """Roll back a validated paired migration inside BEGIN IMMEDIATE and update user_version."""
        if not isinstance(version, int) or version < 1:
            raise ValueError("version must be a positive integer")
        entries = discover_paired_migrations(migrations_dir)
        target = next((e for e in entries if e["version"] == version), None)
        if target is None:
            raise ValueError(f"Migration version {version} not found in {migrations_dir}")

        sql = Path(target["undo_path"]).read_text(encoding="utf-8")
        with self.transaction(immediate=True) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                )
                """
            )
            for stmt in _split_sql_statements(sql):
                conn.execute(stmt)
            conn.execute("DELETE FROM schema_migrations WHERE version = ?", (version,))
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS v FROM schema_migrations"
            ).fetchone()
            new_ver = int(row["v"]) if row else 0
            conn.execute(f"PRAGMA user_version = {new_ver};")

        return {
            "action": "rollback",
            "version": version,
            "name": target["name"],
            "user_version": new_ver,
            "rolled_back": True,
        }

    def get_schema_version(self) -> int:
        conn = self.connect()
        try:
            row = conn.execute("SELECT MAX(version) AS v FROM schema_migrations").fetchone()
            return int(row["v"]) if row and row["v"] is not None else 0
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Compliance Disclosure Records CRUD (YouTube write-only synthetic media)
    # ------------------------------------------------------------------
    def upsert_disclosure_record(
        self,
        project_id: str,
        *,
        youtube_contains_synthetic_media: bool,
        c2pa_applied: bool = False,
        eu_ai_act_art50: bool = False,
        external_video_id: str | None = None,
        submitted_at: str | None = None,
    ) -> dict[str, Any]:
        """Persist or update write-only YouTube/C2PA/EU Art. 50 disclosure metadata."""
        now = utc_now_iso()
        with self.transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO disclosure_records(
                    project_id,
                    youtube_contains_synthetic_media,
                    c2pa_applied,
                    eu_ai_act_art50,
                    external_video_id,
                    submitted_at,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    youtube_contains_synthetic_media = excluded.youtube_contains_synthetic_media,
                    c2pa_applied = excluded.c2pa_applied,
                    eu_ai_act_art50 = excluded.eu_ai_act_art50,
                    external_video_id = excluded.external_video_id,
                    submitted_at = excluded.submitted_at,
                    updated_at = excluded.updated_at
                """,
                (
                    project_id,
                    1 if youtube_contains_synthetic_media else 0,
                    1 if c2pa_applied else 0,
                    1 if eu_ai_act_art50 else 0,
                    external_video_id,
                    submitted_at,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM disclosure_records WHERE project_id = ?",
                (project_id,),
            ).fetchone()
            return dict(row)

    def get_disclosure_record(self, project_id: str) -> dict[str, Any] | None:
        """Retrieve a persisted disclosure record by project_id."""
        conn = self.connect()
        try:
            row = conn.execute(
                "SELECT * FROM disclosure_records WHERE project_id = ?",
                (project_id,),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Projects CRUD
    # ------------------------------------------------------------------
    def upsert_project(
        self,
        project_id: str,
        title: str,
        status: str,
        spec_json: str,
        *,
        brand_kit_id: str | None = None,
        ad_campaign_id: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.transaction(immediate=True) as conn:
            existing = conn.execute(
                "SELECT created_at FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
            created_at = str(existing["created_at"]) if existing else now
            conn.execute(
                """
                INSERT INTO projects(
                    id, title, status, brand_kit_id, ad_campaign_id,
                    spec_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title = excluded.title,
                    status = excluded.status,
                    brand_kit_id = excluded.brand_kit_id,
                    ad_campaign_id = excluded.ad_campaign_id,
                    spec_json = excluded.spec_json,
                    updated_at = excluded.updated_at
                """,
                (
                    project_id,
                    title,
                    status,
                    brand_kit_id,
                    ad_campaign_id,
                    spec_json,
                    created_at,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
            return dict(row)

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        conn = self.connect()
        try:
            row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def list_projects(
        self, *, status: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        conn = self.connect()
        try:
            if status is not None:
                rows = conn.execute(
                    "SELECT * FROM projects WHERE status = ? ORDER BY updated_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM projects ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def delete_project(self, project_id: str) -> bool:
        with self.transaction(immediate=True) as conn:
            cur = conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Brand Kits CRUD
    # ------------------------------------------------------------------
    def upsert_brand_kit(self, kit_id: str, name: str, spec_json: str) -> dict[str, Any]:
        now = utc_now_iso()
        with self.transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO brand_kits(id, name, spec_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    spec_json = excluded.spec_json,
                    updated_at = excluded.updated_at
                """,
                (kit_id, name, spec_json, now),
            )
            row = conn.execute("SELECT * FROM brand_kits WHERE id = ?", (kit_id,)).fetchone()
            return dict(row)

    def get_brand_kit(self, kit_id: str) -> dict[str, Any] | None:
        conn = self.connect()
        try:
            row = conn.execute("SELECT * FROM brand_kits WHERE id = ?", (kit_id,)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def list_brand_kits(self) -> list[dict[str, Any]]:
        conn = self.connect()
        try:
            rows = conn.execute("SELECT * FROM brand_kits ORDER BY updated_at DESC").fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def delete_brand_kit(self, kit_id: str) -> bool:
        with self.transaction(immediate=True) as conn:
            cur = conn.execute("DELETE FROM brand_kits WHERE id = ?", (kit_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Ad Campaigns CRUD
    # ------------------------------------------------------------------
    def upsert_ad_campaign(
        self,
        campaign_id: str,
        name: str,
        sponsor_name: str,
        enabled: bool,
        spec_json: str,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO ad_campaigns(id, name, sponsor_name, enabled, spec_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    sponsor_name = excluded.sponsor_name,
                    enabled = excluded.enabled,
                    spec_json = excluded.spec_json,
                    updated_at = excluded.updated_at
                """,
                (campaign_id, name, sponsor_name, 1 if enabled else 0, spec_json, now),
            )
            row = conn.execute("SELECT * FROM ad_campaigns WHERE id = ?", (campaign_id,)).fetchone()
            return dict(row)

    def get_ad_campaign(self, campaign_id: str) -> dict[str, Any] | None:
        conn = self.connect()
        try:
            row = conn.execute("SELECT * FROM ad_campaigns WHERE id = ?", (campaign_id,)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def list_ad_campaigns(self, *, enabled_only: bool = False) -> list[dict[str, Any]]:
        conn = self.connect()
        try:
            if enabled_only:
                rows = conn.execute(
                    "SELECT * FROM ad_campaigns WHERE enabled = 1 ORDER BY updated_at DESC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM ad_campaigns ORDER BY updated_at DESC"
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def delete_ad_campaign(self, campaign_id: str) -> bool:
        with self.transaction(immediate=True) as conn:
            cur = conn.execute("DELETE FROM ad_campaigns WHERE id = ?", (campaign_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Overlay Templates CRUD
    # ------------------------------------------------------------------
    def upsert_overlay_template(
        self,
        template_id: str,
        name: str,
        layer_type: str,
        spec_json: str,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO overlay_templates(id, name, layer_type, spec_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    layer_type = excluded.layer_type,
                    spec_json = excluded.spec_json,
                    updated_at = excluded.updated_at
                """,
                (template_id, name, layer_type, spec_json, now),
            )
            row = conn.execute(
                "SELECT * FROM overlay_templates WHERE id = ?", (template_id,)
            ).fetchone()
            return dict(row)

    def get_overlay_template(self, template_id: str) -> dict[str, Any] | None:
        conn = self.connect()
        try:
            row = conn.execute(
                "SELECT * FROM overlay_templates WHERE id = ?", (template_id,)
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def list_overlay_templates(self, *, layer_type: str | None = None) -> list[dict[str, Any]]:
        conn = self.connect()
        try:
            if layer_type is not None:
                rows = conn.execute(
                    "SELECT * FROM overlay_templates WHERE layer_type = ? ORDER BY updated_at DESC",
                    (layer_type,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM overlay_templates ORDER BY updated_at DESC"
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def delete_overlay_template(self, template_id: str) -> bool:
        with self.transaction(immediate=True) as conn:
            cur = conn.execute("DELETE FROM overlay_templates WHERE id = ?", (template_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Pronunciation Dictionary CRUD
    # ------------------------------------------------------------------
    def upsert_pron_entry(
        self,
        term: str,
        rule_type: str,
        replacement: str,
        *,
        alphabet: str | None = None,
        lang: str = "fa",
        notes: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO pron_dict(
                    term, rule_type, replacement, alphabet, lang, notes, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(term) DO UPDATE SET
                    rule_type = excluded.rule_type,
                    replacement = excluded.replacement,
                    alphabet = excluded.alphabet,
                    lang = excluded.lang,
                    notes = excluded.notes,
                    updated_at = excluded.updated_at
                """,
                (term, rule_type, replacement, alphabet, lang, notes, now),
            )
            row = conn.execute("SELECT * FROM pron_dict WHERE term = ?", (term,)).fetchone()
            return dict(row)

    def get_pron_entry(self, term: str) -> dict[str, Any] | None:
        conn = self.connect()
        try:
            row = conn.execute("SELECT * FROM pron_dict WHERE term = ?", (term,)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def list_pron_entries(self, *, lang: str | None = None) -> list[dict[str, Any]]:
        conn = self.connect()
        try:
            if lang is not None:
                rows = conn.execute(
                    "SELECT * FROM pron_dict WHERE lang = ? ORDER BY term ASC",
                    (lang,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM pron_dict ORDER BY term ASC").fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def delete_pron_entry(self, term: str) -> bool:
        with self.transaction(immediate=True) as conn:
            cur = conn.execute("DELETE FROM pron_dict WHERE term = ?", (term,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Media Blobs CRUD
    # ------------------------------------------------------------------
    def upsert_media_blob(
        self,
        sha256: str,
        kind: str,
        path: str,
        size_bytes: int,
        *,
        ref_count: int = 1,
        pinned: bool = False,
        last_used_at: str | None = None,
    ) -> dict[str, Any]:
        ts = last_used_at or utc_now_iso()
        with self.transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO media_blobs(
                    sha256, kind, path, size_bytes, ref_count, pinned, last_used_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sha256) DO UPDATE SET
                    kind = excluded.kind,
                    path = excluded.path,
                    size_bytes = excluded.size_bytes,
                    ref_count = excluded.ref_count,
                    pinned = excluded.pinned,
                    last_used_at = excluded.last_used_at
                """,
                (sha256, kind, path, size_bytes, ref_count, 1 if pinned else 0, ts),
            )
            row = conn.execute("SELECT * FROM media_blobs WHERE sha256 = ?", (sha256,)).fetchone()
            return dict(row)

    def get_media_blob(self, sha256: str) -> dict[str, Any] | None:
        conn = self.connect()
        try:
            row = conn.execute("SELECT * FROM media_blobs WHERE sha256 = ?", (sha256,)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def touch_media_blob(self, sha256: str) -> None:
        with self.transaction(immediate=True) as conn:
            conn.execute(
                "UPDATE media_blobs SET last_used_at = ? WHERE sha256 = ?",
                (utc_now_iso(), sha256),
            )

    def delete_media_blob(self, sha256: str) -> bool:
        with self.transaction(immediate=True) as conn:
            cur = conn.execute("DELETE FROM media_blobs WHERE sha256 = ?", (sha256,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Job Steps CRUD
    # ------------------------------------------------------------------
    def upsert_job_step(
        self,
        job_id: str,
        step_key: str,
        stage: str,
        idempotency_key: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        payload_json = json.dumps(payload, sort_keys=True, ensure_ascii=False) if payload else None
        with self.transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO job_steps(
                    job_id, step_key, stage, idempotency_key, payload_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id, step_key) DO UPDATE SET
                    stage = excluded.stage,
                    idempotency_key = excluded.idempotency_key,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (job_id, step_key, stage, idempotency_key, payload_json, now),
            )
            row = conn.execute(
                "SELECT * FROM job_steps WHERE job_id = ? AND step_key = ?",
                (job_id, step_key),
            ).fetchone()
            return dict(row)

    def get_job_steps(self, job_id: str) -> list[dict[str, Any]]:
        conn = self.connect()
        try:
            rows = conn.execute(
                "SELECT * FROM job_steps WHERE job_id = ? ORDER BY updated_at ASC, step_key ASC",
                (job_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Analytics Snapshots CRUD
    # ------------------------------------------------------------------
    def add_analytics_snapshot(
        self,
        project_id: str,
        platform: str,
        *,
        external_id: str | None = None,
        viewed_vs_swiped_pct: float | None = None,
        avg_pct_viewed: float | None = None,
        retention_curve: list[dict[str, Any]] | dict[str, Any] | None = None,
        captured_at: str | None = None,
    ) -> dict[str, Any]:
        ts = captured_at or utc_now_iso()
        curve_json = json.dumps(retention_curve, ensure_ascii=False) if retention_curve else None
        with self.transaction(immediate=True) as conn:
            cur = conn.execute(
                """
                INSERT INTO analytics_snapshots(
                    project_id, platform, external_id, viewed_vs_swiped_pct,
                    avg_pct_viewed, retention_curve_json, captured_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    platform,
                    external_id,
                    viewed_vs_swiped_pct,
                    avg_pct_viewed,
                    curve_json,
                    ts,
                ),
            )
            row = conn.execute(
                "SELECT * FROM analytics_snapshots WHERE id = ?",
                (cur.lastrowid,),
            ).fetchone()
            return dict(row)

    def list_analytics_snapshots(
        self, project_id: str, *, limit: int = 50
    ) -> list[dict[str, Any]]:
        conn = self.connect()
        try:
            rows = conn.execute(
                """
                SELECT * FROM analytics_snapshots
                WHERE project_id = ?
                ORDER BY captured_at DESC
                LIMIT ?
                """,
                (project_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # System Flags & Audit Log
    # ------------------------------------------------------------------
    def set_flag(self, key: str, value: Any) -> None:
        now = utc_now_iso()
        value_json = json.dumps(value, ensure_ascii=False)
        with self.transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO system_flags(key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, value_json, now),
            )

    def get_flag(self, key: str, default: Any = None) -> Any:
        conn = self.connect()
        try:
            row = conn.execute(
                "SELECT value_json FROM system_flags WHERE key = ?",
                (key,),
            ).fetchone()
            if row is None:
                return default
            return json.loads(row["value_json"])
        finally:
            conn.close()

    def append_audit_log(
        self,
        actor: str | None,
        action: str,
        *,
        target: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        safe_detail = redact_value(detail) if detail else None
        detail_json = (
            json.dumps(safe_detail, sort_keys=True, ensure_ascii=False) if safe_detail else None
        )
        with self.transaction(immediate=True) as conn:
            cur = conn.execute(
                """
                INSERT INTO audit_log(actor, action, target, detail_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (actor, action, target, detail_json, now),
            )
            row = conn.execute(
                "SELECT * FROM audit_log WHERE id = ?",
                (cur.lastrowid,),
            ).fetchone()
            return dict(row)

    def list_audit_logs(self, *, limit: int = 100) -> list[dict[str, Any]]:
        conn = self.connect()
        try:
            rows = conn.execute(
                "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Durable Session Token Revocation
    # ------------------------------------------------------------------
    def revoke_token(self, nonce: str, expires_at: float) -> None:
        """Persist a revoked session token nonce until `expires_at` (epoch seconds)."""
        if not nonce:
            return
        now = time.time()
        with self.transaction(immediate=True) as conn:
            conn.execute("DELETE FROM revoked_tokens WHERE expires_at <= ?", (now,))
            conn.execute(
                """
                INSERT INTO revoked_tokens(nonce, expires_at)
                VALUES (?, ?)
                ON CONFLICT(nonce) DO UPDATE SET expires_at = excluded.expires_at
                """,
                (nonce, float(expires_at)),
            )

    def is_token_revoked(self, nonce: str, now: float | None = None) -> bool:
        """Return True iff `nonce` is revoked and has not expired at `now`."""
        if not nonce:
            return False
        ts = time.time() if now is None else float(now)
        conn = self.connect()
        try:
            row = conn.execute(
                "SELECT 1 FROM revoked_tokens WHERE nonce = ? AND expires_at > ?",
                (nonce, ts),
            ).fetchone()
            return row is not None
        finally:
            conn.close()

    def prune_revoked_tokens(self, now: float | None = None) -> int:
        """Delete expired rows from revoked_tokens and return the number deleted."""
        ts = time.time() if now is None else float(now)
        with self.transaction(immediate=True) as conn:
            cur = conn.execute("DELETE FROM revoked_tokens WHERE expires_at <= ?", (ts,))
            return int(cur.rowcount)

    # ------------------------------------------------------------------
    # WAL Maintenance & Online Backup
    # ------------------------------------------------------------------
    def wal_checkpoint(
        self,
        mode: Literal["PASSIVE", "FULL", "RESTART", "TRUNCATE"] = "TRUNCATE",
    ) -> tuple[int, int, int]:
        """Run PRAGMA wal_checkpoint(mode) and return (busy, log_frames, checkpointed_frames)."""
        valid_modes = {"PASSIVE", "FULL", "RESTART", "TRUNCATE"}
        if mode not in valid_modes:
            raise ValueError(f"Unsupported WAL checkpoint mode: {mode}")
        conn = self.connect()
        try:
            row = conn.execute(f"PRAGMA wal_checkpoint({mode});").fetchone()
            if row is None:
                return (0, 0, 0)
            return (int(row[0]), int(row[1]), int(row[2]))
        finally:
            conn.close()

    def online_backup(self, backup_dir: Path, *, retain_days: int = 7) -> Path:
        """Create a consistent online SQLite backup and rotate backups older than `retain_days`."""
        backup_dir = Path(backup_dir)
        backup_dir.mkdir(parents=True, exist_ok=True)

        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
        backup_path = backup_dir / f"persiancraft-backup-{stamp}.db"

        src_conn = self.connect()
        dst_conn = sqlite3.connect(str(backup_path))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
            src_conn.close()

        # Rotate backups older than retain_days
        cutoff_epoch = time.time() - (retain_days * 86400)
        for candidate in backup_dir.glob("persiancraft-backup-*.db"):
            if candidate == backup_path:
                continue
            try:
                if candidate.stat().st_mtime < cutoff_epoch:
                    candidate.unlink(missing_ok=True)
            except OSError:
                continue

        return backup_path
