"""2-phase atomic Credit Governor & ElevenLabs late-2026 cost estimator."""

from __future__ import annotations

import json
import logging
import math
import sqlite3
import threading
import time
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

from persiancraft.core.db import Database, utc_now_iso
from persiancraft.core.domain import AudioBlockSpec
from persiancraft.core.settings import Settings

logger = logging.getLogger(__name__)

# Verified late-2026 ElevenLabs rate table (credits per character)
ELEVENLABS_MODEL_RATES: dict[str, float] = {
    "eleven_v4": 1.0,
    "eleven_v4_turbo": 0.5,
    "eleven_v3": 1.0,
    "eleven_v3_conversational": 0.5,
    "eleven_multilingual_v2": 1.0,
    "eleven_flash_v2_5": 0.5,
    "eleven_turbo_v2_5": 0.5,
}

DEFAULT_MODEL_RATE: float = 1.0
KILL_SWITCH_FLAG_KEY = "synthesis_kill_switch"

# Deprecated ElevenLabs models and their scheduled sunset dates (YYYY-MM-DD)
ELEVENLABS_DEPRECATED_MODELS: dict[str, str] = {
    "music_v1": "2027-01-31",
    "sound_v2": "2027-03-01",
}

# ElevenLabs Music v2.5 & Scribe v3 late-2026 unit pricing constants
MUSIC_CREDITS_PER_MINUTE: float = 1000.0
MUSIC_USD_PER_MINUTE: float = 0.15
SCRIBE_USD_PER_HOUR: float = 0.20


class CreditGovernorError(Exception):
    """Base error raised by the Credit Governor."""


class KillSwitchActiveError(CreditGovernorError):
    """Raised when paid cloud synthesis is blocked by the instant kill-switch."""


class QuotaCapExceededError(CreditGovernorError):
    """Raised when a request exceeds per-request, per-job, or rolling 24h credit caps."""


def estimate_tts_credits(
    text: str,
    model_id: str,
    *,
    promo_mult: float = 1.0,
) -> int:
    """Estimate ElevenLabs TTS credits for a text string and model ID."""
    if promo_mult < 0:
        raise ValueError("promo_mult must be >= 0")
    if not text:
        return 0
    rate = ELEVENLABS_MODEL_RATES.get(model_id, DEFAULT_MODEL_RATE)
    return math.ceil(len(text) * rate * promo_mult)


def estimate_sfx_credits(
    duration_seconds: float | None,
    *,
    promo_mult: float = 1.0,
) -> int:
    """Estimate ElevenLabs SFX credits (40 cr/s if manual < 5.0s else 200 cr flat)."""
    if promo_mult < 0:
        raise ValueError("promo_mult must be >= 0")
    if duration_seconds is not None and duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive when specified")
    is_short_manual = duration_seconds is not None and duration_seconds < 5.0
    base = 40.0 * duration_seconds if is_short_manual else 200.0
    return math.ceil(base * promo_mult)


def estimate_music_credits(
    duration_seconds: float,
    *,
    model_id: str = "music_v2_5",
    promo_mult: float = 1.0,
) -> int:
    """Estimate ElevenLabs Music credits (~1000 cr/min for music_v2_5); reject deprecated models."""
    if model_id in ELEVENLABS_DEPRECATED_MODELS:
        sunset = ELEVENLABS_DEPRECATED_MODELS[model_id]
        raise ValueError(
            f"Model '{model_id}' is deprecated (sunsets {sunset}); use 'music_v2_5' instead"
        )
    if promo_mult < 0:
        raise ValueError("promo_mult must be >= 0")
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be strictly positive")
    return math.ceil((duration_seconds / 60.0) * MUSIC_CREDITS_PER_MINUTE * promo_mult)


def estimate_scribe_cost_usd(duration_seconds: float) -> float:
    """Estimate ElevenLabs Scribe v3 transcription cost in USD ($0.20/hr)."""
    if duration_seconds < 0:
        raise ValueError("duration_seconds must be non-negative")
    if duration_seconds == 0:
        return 0.0
    return round((duration_seconds / 3600.0) * SCRIBE_USD_PER_HOUR, 6)


class CreditLedger:
    """SQLite WAL 2-phase atomic credit reservation ledger with kill-switch and rolling 24h cap."""

    def __init__(self, db: Database, settings: Settings) -> None:
        self.db = db
        self.settings = settings
        self._reconcile_lock = threading.Lock()
        self._last_reconcile_mono: float = 0.0
        self._reconcile_interval_seconds: float = 30.0
        self._active_job_counts: dict[str, int] = {}
        self._active_job_ids: set[str] = set()

    def register_active_job(self, job_id: str) -> None:
        """Mark a job/project/reservation ID active so stale reconciliation skips it."""
        if job_id:
            with self._reconcile_lock:
                self._active_job_counts[job_id] = self._active_job_counts.get(job_id, 0) + 1
                self._active_job_ids.add(job_id)

    def unregister_active_job(self, job_id: str) -> None:
        """Unmark a previously active job/project/reservation ID."""
        if job_id:
            with self._reconcile_lock:
                remaining = self._active_job_counts.get(job_id, 0) - 1
                if remaining > 0:
                    self._active_job_counts[job_id] = remaining
                else:
                    self._active_job_counts.pop(job_id, None)
                    self._active_job_ids.discard(job_id)

    @contextmanager
    def track_active_job(self, job_id: str) -> Generator[None]:
        """Keep `job_id` (or reservation/project ID) protected from stale reaping during work."""
        self.register_active_job(job_id)
        try:
            yield
        finally:
            self.unregister_active_job(job_id)

    def _maybe_reconcile_stale(self) -> int:
        now_mono = time.monotonic()
        with self._reconcile_lock:
            if (now_mono - self._last_reconcile_mono) < self._reconcile_interval_seconds:
                return 0
            self._last_reconcile_mono = now_mono
        return self.reconcile_stale_reservations()

    def estimate_tts_credits(
        self,
        text: str,
        model_id: str,
        *,
        promo_mult: float = 1.0,
    ) -> int:
        return estimate_tts_credits(text, model_id, promo_mult=promo_mult)

    def estimate_sfx_credits(
        self,
        duration_seconds: float | None,
        *,
        promo_mult: float = 1.0,
    ) -> int:
        return estimate_sfx_credits(duration_seconds, promo_mult=promo_mult)

    def estimate_music_credits(
        self,
        duration_seconds: float,
        *,
        model_id: str = "music_v2_5",
        promo_mult: float = 1.0,
    ) -> int:
        return estimate_music_credits(duration_seconds, model_id=model_id, promo_mult=promo_mult)

    def estimate_scribe_cost_usd(self, duration_seconds: float) -> float:
        return estimate_scribe_cost_usd(duration_seconds)

    def set_kill_switch(self, enabled: bool) -> None:
        """Persist instant synthesis kill-switch state in system_flags + audit log."""
        flag_val = bool(enabled)
        self.db.set_flag(KILL_SWITCH_FLAG_KEY, flag_val)
        self.db.append_audit_log(
            actor="system",
            action="set_synthesis_kill_switch",
            target=KILL_SWITCH_FLAG_KEY,
            detail={"enabled": flag_val},
        )

    def _is_db_kill_switch_active(self, conn: sqlite3.Connection) -> bool:
        row = conn.execute(
            "SELECT value_json FROM system_flags WHERE key = ?",
            (KILL_SWITCH_FLAG_KEY,),
        ).fetchone()
        if row is None:
            return False
        return bool(json.loads(row["value_json"]))

    def is_kill_switch_active(self) -> bool:
        """Return True if either Settings or DB system_flags enables synthesis_kill_switch."""
        if self.settings.synthesis_kill_switch:
            return True
        return bool(self.db.get_flag(KILL_SWITCH_FLAG_KEY, False))

    def _daily_spent_or_reserved_on_conn(self, conn: sqlite3.Connection) -> int:
        cutoff = (datetime.now(UTC) - timedelta(hours=24)).isoformat()
        row = conn.execute(
            """
            SELECT COALESCE(
                SUM(
                    CASE
                        WHEN status = 'COMMITTED' THEN COALESCE(actual_credits, est_credits)
                        WHEN status = 'RESERVED' THEN est_credits
                        ELSE 0
                    END
                ),
                0
            ) AS total
            FROM credit_ledger
            WHERE status IN ('RESERVED', 'COMMITTED')
              AND created_at >= ?
            """,
            (cutoff,),
        ).fetchone()
        return int(row["total"]) if row and row["total"] is not None else 0

    def daily_spent_or_reserved(self) -> int:
        """Return total credits COMMITTED or RESERVED within the rolling 24-hour window."""
        self._maybe_reconcile_stale()
        conn = self.db.connect()
        try:
            return self._daily_spent_or_reserved_on_conn(conn)
        finally:
            conn.close()

    def _project_spent_or_reserved_on_conn(
        self, conn: sqlite3.Connection, project_id: str
    ) -> int:
        if not project_id:
            return 0
        row = conn.execute(
            """
            SELECT COALESCE(
                SUM(
                    CASE
                        WHEN status = 'COMMITTED' THEN COALESCE(actual_credits, est_credits)
                        WHEN status = 'RESERVED' THEN est_credits
                        ELSE 0
                    END
                ),
                0
            ) AS total
            FROM credit_ledger
            WHERE project_id = ?
              AND status IN ('RESERVED', 'COMMITTED')
            """,
            (project_id,),
        ).fetchone()
        return int(row["total"]) if row and row["total"] is not None else 0

    def estimate_project_preflight(
        self,
        blocks: list[AudioBlockSpec],
        cached_keys: set[str],
        *,
        promo_mult: float = 1.0,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        """Compute pre-flight cost breakdown distinguishing CAS-cached (0 cr) vs uncached blocks."""
        cached_blocks: list[dict[str, Any]] = []
        uncached_blocks: list[dict[str, Any]] = []
        seen_uncached_keys: set[str] = set()
        total_estimated_credits = 0
        saved_credits = 0
        oversized_block_indices: list[int] = []

        for block in blocks:
            chars = len(block.combined_tts_text)
            raw_est = self.estimate_tts_credits(
                block.combined_tts_text,
                block.model_id,
                promo_mult=promo_mult,
            )
            if block.cache_key and (
                block.cache_key in cached_keys or block.cache_key in seen_uncached_keys
            ):
                saved_credits += raw_est
                cached_blocks.append(
                    {
                        "block_index": block.block_index,
                        "is_hook_block": block.is_hook_block,
                        "cache_key": block.cache_key,
                        "chars": chars,
                        "est_credits": 0,
                        "saved_credits": raw_est,
                    }
                )
            else:
                if block.cache_key:
                    seen_uncached_keys.add(block.cache_key)
                total_estimated_credits += raw_est
                if chars > self.settings.max_chars_per_request:
                    oversized_block_indices.append(block.block_index)
                uncached_blocks.append(
                    {
                        "block_index": block.block_index,
                        "is_hook_block": block.is_hook_block,
                        "cache_key": block.cache_key,
                        "chars": chars,
                        "model_id": block.model_id,
                        "est_credits": raw_est,
                    }
                )

        kill_switch_active = self.is_kill_switch_active()
        conn = self.db.connect()
        try:
            daily_used = self._daily_spent_or_reserved_on_conn(conn)
            project_used = (
                self._project_spent_or_reserved_on_conn(conn, project_id) if project_id else 0
            )
        finally:
            conn.close()
        daily_cap = self.settings.daily_credit_cap
        daily_remaining = max(0, daily_cap - daily_used)
        max_per_job = self.settings.max_credits_per_job

        reasons: list[str] = []
        if kill_switch_active and uncached_blocks:
            reasons.append("synthesis_kill_switch is active")
        if oversized_block_indices:
            reasons.append(
                f"Block(s) {oversized_block_indices} exceed max_chars_per_request "
                f"({self.settings.max_chars_per_request})"
            )
        if total_estimated_credits > 0 and (project_used + total_estimated_credits > max_per_job):
            reasons.append(
                f"Estimated job credits ({project_used} + {total_estimated_credits}) exceed "
                f"max_credits_per_job ({max_per_job})"
            )
        if total_estimated_credits > 0 and (daily_used + total_estimated_credits > daily_cap):
            reasons.append(
                f"Daily credits ({daily_used} + {total_estimated_credits}) exceed "
                f"daily_credit_cap ({daily_cap})"
            )

        return {
            "can_proceed": len(reasons) == 0,
            "reasons": reasons,
            "kill_switch_active": kill_switch_active,
            "total_blocks": len(blocks),
            "cached_count": len(cached_blocks),
            "uncached_count": len(uncached_blocks),
            "cached_blocks": cached_blocks,
            "uncached_blocks": uncached_blocks,
            "total_estimated_credits": total_estimated_credits,
            "saved_credits": saved_credits,
            "project_used_credits": project_used,
            "daily_used_credits": daily_used,
            "daily_credit_cap": daily_cap,
            "daily_remaining_credits": daily_remaining,
            "max_credits_per_job": max_per_job,
        }

    def reserve(
        self,
        project_id: str,
        block_hash: str,
        provider: str,
        model_id: str,
        est_credits: int,
        char_count: int,
    ) -> str:
        """Atomically reserve credits inside BEGIN IMMEDIATE, enforcing kill-switch and all caps."""
        if est_credits < 0 or char_count < 0:
            raise ValueError("est_credits and char_count must be non-negative")

        self._maybe_reconcile_stale()
        reservation_id = f"res_{uuid.uuid4().hex}"
        now = utc_now_iso()

        with self.db.transaction(immediate=True) as conn:
            if self.settings.synthesis_kill_switch or self._is_db_kill_switch_active(conn):
                raise KillSwitchActiveError(
                    "Synthesis kill-switch is active; refusing to reserve credits"
                )

            if char_count > self.settings.max_chars_per_request:
                raise QuotaCapExceededError(
                    f"Request char_count ({char_count}) exceeds "
                    f"max_chars_per_request ({self.settings.max_chars_per_request})"
                )

            project_used = self._project_spent_or_reserved_on_conn(conn, project_id)
            if est_credits > self.settings.max_credits_per_job or (
                project_used + est_credits > self.settings.max_credits_per_job
            ):
                raise QuotaCapExceededError(
                    f"Job credits ({project_used} + {est_credits}) exceed "
                    f"max_credits_per_job ({self.settings.max_credits_per_job})"
                )

            daily_used = self._daily_spent_or_reserved_on_conn(conn)
            if daily_used + est_credits > self.settings.daily_credit_cap:
                raise QuotaCapExceededError(
                    f"Rolling 24h credits ({daily_used} + {est_credits}) exceed "
                    f"daily_credit_cap ({self.settings.daily_credit_cap})"
                )

            conn.execute(
                """
                INSERT INTO credit_ledger(
                    reservation_id, project_id, block_hash, provider, model_id,
                    est_credits, actual_credits, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, 'RESERVED', ?, ?)
                """,
                (
                    reservation_id,
                    project_id,
                    block_hash,
                    provider,
                    model_id,
                    est_credits,
                    now,
                    now,
                ),
            )

        return reservation_id

    def commit(self, reservation_id: str, actual_credits: int) -> None:
        """Finalize a RESERVED ledger entry with actual credits billed."""
        if actual_credits < 0:
            raise ValueError("actual_credits must be non-negative")
        now = utc_now_iso()
        reaped_recovery = False
        with self.db.transaction(immediate=True) as conn:
            row = conn.execute(
                "SELECT status FROM credit_ledger WHERE reservation_id = ?",
                (reservation_id,),
            ).fetchone()
            if row is None:
                raise CreditGovernorError(f"Reservation '{reservation_id}' not found")
            if row["status"] == "RELEASED" and actual_credits > 0:
                reaped_recovery = True
            elif row["status"] != "RESERVED":
                raise CreditGovernorError(
                    f"Cannot commit reservation '{reservation_id}' in state '{row['status']}'"
                )
            conn.execute(
                """
                UPDATE credit_ledger
                SET status = 'COMMITTED', actual_credits = ?, updated_at = ?
                WHERE reservation_id = ?
                """,
                (actual_credits, now, reservation_id),
            )
            if reaped_recovery:
                detail_json = json.dumps(
                    {
                        "previous_status": "RELEASED",
                        "actual_credits": actual_credits,
                        "warning": "reservation_reaped_before_commit",
                    },
                    sort_keys=True,
                    ensure_ascii=False,
                )
                conn.execute(
                    """
                    INSERT INTO audit_log(actor, action, target, detail_json, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    ("system", "credit_commit_after_reap", reservation_id, detail_json, now),
                )
        if reaped_recovery:
            logger.warning(
                "Committed real spend (%d credits) on reaped reservation '%s'",
                actual_credits,
                reservation_id,
            )

    def release(self, reservation_id: str) -> None:
        """Release an unused/failed reservation so credits are returned to the rolling cap."""
        now = utc_now_iso()
        with self.db.transaction(immediate=True) as conn:
            row = conn.execute(
                "SELECT status FROM credit_ledger WHERE reservation_id = ?",
                (reservation_id,),
            ).fetchone()
            if row is None:
                raise CreditGovernorError(f"Reservation '{reservation_id}' not found")
            if row["status"] == "RELEASED":
                return
            if row["status"] != "RESERVED":
                raise CreditGovernorError(
                    f"Cannot release reservation '{reservation_id}' in state '{row['status']}'"
                )
            conn.execute(
                """
                UPDATE credit_ledger
                SET status = 'RELEASED', actual_credits = 0, updated_at = ?
                WHERE reservation_id = ?
                """,
                (now, reservation_id),
            )

    def reconcile_stale_reservations(
        self,
        ttl_seconds: int = 300,
        *,
        exclude_job_ids: set[str] | None = None,
    ) -> int:
        """Release RESERVED rows older than `ttl_seconds` atomically inside BEGIN IMMEDIATE."""
        if ttl_seconds < 0:
            raise ValueError("ttl_seconds must be >= 0")
        with self._reconcile_lock:
            self._last_reconcile_mono = time.monotonic()
            excluded = set(self._active_job_ids)
        if exclude_job_ids:
            excluded.update(exclude_job_ids)

        now_dt = datetime.now(UTC)
        now_iso = now_dt.isoformat()
        cutoff_iso = (now_dt - timedelta(seconds=ttl_seconds)).isoformat()
        with self.db.transaction(immediate=True) as conn:
            if excluded:
                rows = conn.execute(
                    """
                    SELECT reservation_id, project_id FROM credit_ledger
                    WHERE status = 'RESERVED'
                      AND created_at < ?
                    """,
                    (cutoff_iso,),
                ).fetchall()
                to_release = [
                    str(row["reservation_id"])
                    for row in rows
                    if str(row["reservation_id"]) not in excluded
                    and str(row["project_id"] or "") not in excluded
                ]
                released = 0
                for res_id in to_release:
                    cur = conn.execute(
                        """
                        UPDATE credit_ledger
                        SET status = 'RELEASED', actual_credits = 0, updated_at = ?
                        WHERE reservation_id = ?
                          AND status = 'RESERVED'
                        """,
                        (now_iso, res_id),
                    )
                    released += int(cur.rowcount)
                return released
            cur = conn.execute(
                """
                UPDATE credit_ledger
                SET status = 'RELEASED', actual_credits = 0, updated_at = ?
                WHERE status = 'RESERVED'
                  AND created_at < ?
                """,
                (now_iso, cutoff_iso),
            )
            return int(cur.rowcount)

    def get_reservation(self, reservation_id: str) -> dict[str, Any] | None:
        """Fetch a single credit ledger record by reservation_id."""
        conn = self.db.connect()
        try:
            row = conn.execute(
                "SELECT * FROM credit_ledger WHERE reservation_id = ?",
                (reservation_id,),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()
