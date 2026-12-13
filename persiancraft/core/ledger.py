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
from decimal import ROUND_CEILING, Decimal
from typing import Any, Literal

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

# Canonical Decimal video-gen pricing & WAI intent constants
CANONICAL_USD_PER_CREDIT = Decimal("0.00015")  # $0.15 / 1,000 cr
JENCA_VND_FX_BUFFER = Decimal("1.05")
VIDEO_GEN_PROVIDER_PREFIX = "video_gen:"
VIDEO_GEN_INTENT_STAGE = "video_gen_intent"
VIDEO_GEN_HEARTBEAT_FRESH_SECONDS = 120
VIDEO_GEN_STALE_TTL_SECONDS = 1200


def usd_to_canonical_credits(usd: Decimal) -> int:
    """Convert an exact Decimal USD amount to canonical integer credits (0 if <= 0, else >= 1)."""
    if usd <= 0:
        return 0
    raw = (usd / CANONICAL_USD_PER_CREDIT).to_integral_value(rounding=ROUND_CEILING)
    return max(1, int(raw))


def _parse_iso_dt(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt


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
        return self.reconcile_stale_reservations() + self.reconcile_unknown_outcomes()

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

    def _sum_credits_since(
        self,
        conn: sqlite3.Connection,
        *,
        since_iso: str | None = None,
        project_id: str | None = None,
        statuses: tuple[str, ...] = ("RESERVED", "COMMITTED", "UNKNOWN_OUTCOME"),
        spend_category: Literal["audio_llm", "video_gen", "all"] = "audio_llm",
    ) -> int:
        """Sum ledger spend/reservations filtered by statuses, spend_category, cutoff & project."""
        if not statuses:
            return 0
        clauses = [f"status IN ({', '.join('?' for _ in statuses)})"]
        params: list[Any] = list(statuses)
        if spend_category == "video_gen":
            clauses.append("provider GLOB 'video_gen:*'")
        elif spend_category == "audio_llm":
            clauses.append("provider NOT GLOB 'video_gen:*'")
        elif spend_category != "all":
            raise ValueError(f"Unsupported spend_category: {spend_category!r}")
        if since_iso is not None:
            clauses.append("created_at >= ?")
            params.append(since_iso)
        if project_id is not None:
            clauses.append("project_id = ?")
            params.append(project_id)
        sql = (
            "SELECT COALESCE(SUM(CASE "  # noqa: S608
            "WHEN status = 'COMMITTED' THEN COALESCE(actual_credits, est_credits) "
            "WHEN status IN ('RESERVED', 'UNKNOWN_OUTCOME') THEN est_credits "
            "ELSE 0 END), 0) AS total "
            f"FROM credit_ledger WHERE {' AND '.join(clauses)}"
        )
        row = conn.execute(sql, tuple(params)).fetchone()
        return int(row["total"]) if row and row["total"] is not None else 0

    def _daily_spent_or_reserved_on_conn(
        self,
        conn: sqlite3.Connection,
        *,
        spend_category: Literal["audio_llm", "video_gen", "all"] = "audio_llm",
    ) -> int:
        cutoff = (datetime.now(UTC) - timedelta(hours=24)).isoformat()
        return self._sum_credits_since(conn, since_iso=cutoff, spend_category=spend_category)

    def daily_spent_or_reserved(
        self,
        *,
        spend_category: Literal["audio_llm", "video_gen", "all"] = "audio_llm",
    ) -> int:
        """Return total credits COMMITTED/RESERVED/UNKNOWN_OUTCOME within the rolling 24h window."""
        self._maybe_reconcile_stale()
        with self.db.read_connection() as conn:
            return self._daily_spent_or_reserved_on_conn(conn, spend_category=spend_category)

    def _project_spent_or_reserved_on_conn(
        self,
        conn: sqlite3.Connection,
        project_id: str,
        *,
        spend_category: Literal["audio_llm", "video_gen", "all"] = "audio_llm",
    ) -> int:
        if not project_id:
            return 0
        return self._sum_credits_since(
            conn,
            project_id=project_id,
            spend_category=spend_category,
        )

    def project_spent_or_reserved(
        self,
        project_id: str,
        *,
        spend_category: Literal["audio_llm", "video_gen", "all"] = "audio_llm",
    ) -> int:
        """Return total project credits for a spend category."""
        self._maybe_reconcile_stale()
        with self.db.read_connection() as conn:
            return self._project_spent_or_reserved_on_conn(
                conn,
                project_id,
                spend_category=spend_category,
            )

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
        with self.db.read_connection() as conn:
            daily_used = self._daily_spent_or_reserved_on_conn(conn)
            project_used = (
                self._project_spent_or_reserved_on_conn(conn, project_id) if project_id else 0
            )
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
        cleaned_provider = provider.strip()
        if not cleaned_provider:
            raise ValueError("provider must be non-empty")
        if cleaned_provider.lower().startswith(VIDEO_GEN_PROVIDER_PREFIX):
            raise ValueError(
                "video_gen:* providers must use reserve_with_intent(), not reserve()"
            )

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
                    cleaned_provider,
                    model_id,
                    est_credits,
                    now,
                    now,
                ),
            )

        return reservation_id

    def _update_intent_step_status(
        self,
        conn: sqlite3.Connection,
        reservation_id: str,
        *,
        status: str,
        now_iso: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        job_id = f"vg:{reservation_id}"
        step_rows = conn.execute(
            "SELECT step_key, payload_json FROM job_steps WHERE job_id = ? AND stage = ?",
            (job_id, VIDEO_GEN_INTENT_STAGE),
        ).fetchall()
        if not step_rows:
            return
        for step_row in step_rows:
            try:
                payload = json.loads(step_row["payload_json"]) if step_row["payload_json"] else {}
            except ValueError:
                payload = {}
            if not isinstance(payload, dict):
                payload = {}
            payload["status"] = status
            payload["updated_at"] = now_iso
            if extra:
                payload.update(extra)
            conn.execute(
                """
                UPDATE job_steps
                SET payload_json = ?, updated_at = ?
                WHERE job_id = ? AND step_key = ?
                """,
                (
                    json.dumps(payload, sort_keys=True, ensure_ascii=False),
                    now_iso,
                    job_id,
                    str(step_row["step_key"]),
                ),
            )

    def reserve_with_intent(
        self,
        project_id: str,
        block_hash: str,
        provider_id: str,
        model_id: str,
        est_credits: int,
        *,
        idempotency_key: str | None = None,
        step_key: str = "intent",
        manifest_max_credits: int | None = None,
        extra_payload: dict[str, Any] | None = None,
    ) -> str:
        """Atomically reserve video_gen credits + WAI job_steps intent in one BEGIN IMMEDIATE."""
        if est_credits < 0:
            raise ValueError("est_credits must be non-negative")
        cleaned_pid = provider_id.strip().lower()
        if cleaned_pid.startswith(VIDEO_GEN_PROVIDER_PREFIX):
            short_provider = cleaned_pid[len(VIDEO_GEN_PROVIDER_PREFIX) :].strip()
        else:
            short_provider = cleaned_pid
        if not short_provider:
            raise ValueError("provider_id must be non-empty")
        normalized_provider = f"{VIDEO_GEN_PROVIDER_PREFIX}{short_provider}"

        self._maybe_reconcile_stale()
        reservation_id = f"res_{uuid.uuid4().hex}"
        now = utc_now_iso()
        idem_key = idempotency_key or f"{project_id}:{short_provider}:{block_hash}"
        lookup_keys: list[str] = [idem_key]
        if idempotency_key is None:
            raw_legacy_norm = (
                provider_id
                if provider_id.startswith(VIDEO_GEN_PROVIDER_PREFIX)
                else f"{VIDEO_GEN_PROVIDER_PREFIX}{provider_id}"
            )
            raw_legacy_short = raw_legacy_norm[len(VIDEO_GEN_PROVIDER_PREFIX) :]
            stripped_pid = provider_id.strip()
            stripped_legacy_short = (
                stripped_pid[len(VIDEO_GEN_PROVIDER_PREFIX) :].strip()
                if stripped_pid.lower().startswith(VIDEO_GEN_PROVIDER_PREFIX)
                else stripped_pid
            )
            for legacy_short in (raw_legacy_short, stripped_legacy_short):
                if legacy_short:
                    legacy_key = f"{project_id}:{legacy_short}:{block_hash}"
                    if legacy_key not in lookup_keys:
                        lookup_keys.append(legacy_key)

        with self.db.transaction(immediate=True) as conn:
            if self.settings.synthesis_kill_switch or self._is_db_kill_switch_active(conn):
                raise KillSwitchActiveError(
                    "Synthesis kill-switch is active; refusing to reserve video_gen credits"
                )

            if not self.settings.video_budget_enabled:
                raise QuotaCapExceededError(
                    "Paid cloud video generation is disabled (video_budget_enabled=False)"
                )

            effective_job_cap = self.settings.video_max_credits_per_job
            if manifest_max_credits is not None:
                if manifest_max_credits < 0:
                    raise ValueError("manifest_max_credits must be non-negative")
                if self.settings.allow_manifest_cap_override:
                    effective_job_cap = manifest_max_credits
                else:
                    effective_job_cap = min(effective_job_cap, manifest_max_credits)

            project_used = self._project_spent_or_reserved_on_conn(
                conn,
                project_id,
                spend_category="video_gen",
            )
            if est_credits > effective_job_cap or (project_used + est_credits > effective_job_cap):
                raise QuotaCapExceededError(
                    f"Video job credits ({project_used} + {est_credits}) exceed "
                    f"video_max_credits_per_job ({effective_job_cap})"
                )

            daily_used = self._daily_spent_or_reserved_on_conn(conn, spend_category="video_gen")
            if daily_used + est_credits > self.settings.video_daily_credit_cap:
                raise QuotaCapExceededError(
                    f"Rolling 24h video credits ({daily_used} + {est_credits}) exceed "
                    f"video_daily_credit_cap ({self.settings.video_daily_credit_cap})"
                )

            placeholders = ", ".join("?" for _ in lookup_keys)
            existing_steps = conn.execute(
                f"""
                SELECT job_id, step_key, idempotency_key, payload_json
                FROM job_steps
                WHERE idempotency_key IN ({placeholders})
                """,  # noqa: S608
                tuple(lookup_keys),
            ).fetchall()
            released_to_archive: list[tuple[str, str, str, str]] = []
            for existing_step in existing_steps:
                existing_job_id = str(existing_step["job_id"])
                existing_step_key = str(existing_step["step_key"])
                matched_idem_key = str(existing_step["idempotency_key"])
                existing_res_id = (
                    existing_job_id[3:]
                    if existing_job_id.startswith("vg:")
                    else existing_job_id
                )
                try:
                    existing_payload = json.loads(existing_step["payload_json"] or "{}")
                    if isinstance(existing_payload, dict) and existing_payload.get(
                        "reservation_id"
                    ):
                        existing_res_id = str(existing_payload["reservation_id"])
                except json.JSONDecodeError:
                    existing_payload = {}
                existing_ledger = conn.execute(
                    "SELECT status FROM credit_ledger WHERE reservation_id = ?",
                    (existing_res_id,),
                ).fetchone()
                existing_status = (
                    str(existing_ledger["status"]) if existing_ledger is not None else "UNKNOWN"
                )
                if existing_status == "RELEASED":
                    released_to_archive.append(
                        (matched_idem_key, existing_res_id, existing_job_id, existing_step_key)
                    )
                else:
                    raise CreditGovernorError(
                        f"Existing intent for idempotency_key '{matched_idem_key}' "
                        f"(reservation '{existing_res_id}', status='{existing_status}') "
                        "prevents duplicate dispatch; reconcile before retrying"
                    )
            for matched_idem_key, existing_res_id, existing_job_id, existing_step_key in (
                released_to_archive
            ):
                # Preserve prior audit record under an archived idempotency key so
                # a verified retry after an unbilled failure/release can proceed.
                archived_key = f"{matched_idem_key}:released:{existing_res_id}"
                conn.execute(
                    """
                    UPDATE job_steps
                    SET idempotency_key = ?
                    WHERE job_id = ? AND step_key = ?
                    """,
                    (archived_key, existing_job_id, existing_step_key),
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
                    normalized_provider,
                    model_id,
                    est_credits,
                    now,
                    now,
                ),
            )

            intent_payload: dict[str, Any] = {
                "status": "DISPATCH_IN_FLIGHT",
                "reservation_id": reservation_id,
                "project_id": project_id,
                "provider": short_provider,
                "model_id": model_id,
                "heartbeat_at": now,
                "remote_job_id": None,
                "poll_cursor": {},
            }
            if extra_payload:
                intent_payload.update(extra_payload)

            conn.execute(
                """
                INSERT INTO job_steps(
                    job_id, step_key, stage, idempotency_key, payload_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id, step_key) DO UPDATE SET
                    stage=excluded.stage,
                    idempotency_key=excluded.idempotency_key,
                    payload_json=excluded.payload_json,
                    updated_at=excluded.updated_at
                """,
                (
                    f"vg:{reservation_id}",
                    step_key,
                    VIDEO_GEN_INTENT_STAGE,
                    idem_key,
                    json.dumps(intent_payload, sort_keys=True, ensure_ascii=False),
                    now,
                ),
            )

        return reservation_id

    def refresh_intent_heartbeat(
        self,
        reservation_id: str,
        *,
        remote_job_id: str | None = None,
        poll_cursor: dict[str, Any] | None = None,
        extra_updates: dict[str, Any] | None = None,
        step_key: str = "intent",
    ) -> dict[str, Any]:
        """Refresh a video_gen WAI heartbeat and optional remote_job_id/poll_cursor atomically."""
        now = utc_now_iso()
        job_id = f"vg:{reservation_id}"
        with self.db.transaction(immediate=True) as conn:
            row = conn.execute(
                "SELECT payload_json FROM job_steps WHERE job_id = ? AND step_key = ?",
                (job_id, step_key),
            ).fetchone()
            if row is None:
                raise CreditGovernorError(
                    f"Intent step for reservation '{reservation_id}' not found"
                )
            payload = json.loads(row["payload_json"]) if row["payload_json"] else {}
            if not isinstance(payload, dict):
                payload = {}
            payload["heartbeat_at"] = now
            if remote_job_id is not None:
                payload["remote_job_id"] = remote_job_id
            if poll_cursor is not None:
                payload["poll_cursor"] = dict(poll_cursor)
            if extra_updates:
                payload.update(extra_updates)
            conn.execute(
                """
                UPDATE job_steps
                SET payload_json = ?, updated_at = ?
                WHERE job_id = ? AND step_key = ?
                """,
                (
                    json.dumps(payload, sort_keys=True, ensure_ascii=False),
                    now,
                    job_id,
                    step_key,
                ),
            )
            return payload

    def refresh_reserved_heartbeat(
        self,
        reservation_id: str,
        *,
        remote_job_id: str | None = None,
        poll_cursor: dict[str, Any] | None = None,
        extra_updates: dict[str, Any] | None = None,
        step_key: str = "intent",
    ) -> bool:
        """Atomically refresh WAI heartbeat iff `credit_ledger` row is still `RESERVED`."""
        now = utc_now_iso()
        job_id = f"vg:{reservation_id}"
        with self.db.transaction(immediate=True) as conn:
            ledger_row = conn.execute(
                "SELECT status FROM credit_ledger WHERE reservation_id = ?",
                (reservation_id,),
            ).fetchone()
            if ledger_row is None or str(ledger_row["status"]) != "RESERVED":
                return False
            step_rows = conn.execute(
                "SELECT step_key, payload_json FROM job_steps WHERE job_id = ? AND step_key = ?",
                (job_id, step_key),
            ).fetchall()
            if not step_rows:
                step_rows = conn.execute(
                    "SELECT step_key, payload_json FROM job_steps WHERE job_id = ? AND stage = ?",
                    (job_id, VIDEO_GEN_INTENT_STAGE),
                ).fetchall()
            if not step_rows:
                return False
            for row in step_rows:
                try:
                    payload = json.loads(row["payload_json"]) if row["payload_json"] else {}
                except ValueError:
                    payload = {}
                if not isinstance(payload, dict):
                    payload = {}
                payload["heartbeat_at"] = now
                if remote_job_id is not None:
                    payload["remote_job_id"] = remote_job_id
                if poll_cursor is not None:
                    payload["poll_cursor"] = dict(poll_cursor)
                if extra_updates:
                    payload.update(extra_updates)
                conn.execute(
                    """
                    UPDATE job_steps
                    SET payload_json = ?, updated_at = ?
                    WHERE job_id = ? AND step_key = ?
                    """,
                    (
                        json.dumps(payload, sort_keys=True, ensure_ascii=False),
                        now,
                        job_id,
                        str(row["step_key"]),
                    ),
                )
            return True

    def claim_reserved_dispatch(
        self,
        reservation_id: str,
        *,
        step_key: str = "intent",
    ) -> bool:
        """Atomically verify RESERVED status & refresh heartbeat right before provider submit."""
        now = utc_now_iso()
        job_id = f"vg:{reservation_id}"
        with self.db.transaction(immediate=True) as conn:
            ledger_row = conn.execute(
                "SELECT status FROM credit_ledger WHERE reservation_id = ?",
                (reservation_id,),
            ).fetchone()
            if ledger_row is None or str(ledger_row["status"]) != "RESERVED":
                return False
            step_rows = conn.execute(
                "SELECT step_key, payload_json FROM job_steps WHERE job_id = ? AND step_key = ?",
                (job_id, step_key),
            ).fetchall()
            if not step_rows:
                step_rows = conn.execute(
                    "SELECT step_key, payload_json FROM job_steps WHERE job_id = ? AND stage = ?",
                    (job_id, VIDEO_GEN_INTENT_STAGE),
                ).fetchall()
            if not step_rows:
                return False
            for row in step_rows:
                try:
                    payload = json.loads(row["payload_json"]) if row["payload_json"] else {}
                except ValueError:
                    payload = {}
                if not isinstance(payload, dict):
                    payload = {}
                payload["heartbeat_at"] = now
                payload["dispatch_claimed_at"] = now
                payload["status"] = "DISPATCH_CLAIMED"
                conn.execute(
                    """
                    UPDATE job_steps
                    SET payload_json = ?, updated_at = ?
                    WHERE job_id = ? AND step_key = ?
                    """,
                    (
                        json.dumps(payload, sort_keys=True, ensure_ascii=False),
                        now,
                        job_id,
                        str(row["step_key"]),
                    ),
                )
            return True

    def commit_reserved(self, reservation_id: str, actual_credits: int) -> None:
        """Atomically settle a live-download reservation ONLY if it is still `RESERVED`.

        Unlike `commit()` (which also settles `UNKNOWN_OUTCOME` rows during reconciliation),
        live download settlement MUST fail closed if the reservation lost its `RESERVED` lease.
        """
        if actual_credits < 0:
            raise ValueError("actual_credits must be non-negative")
        now = utc_now_iso()
        with self.db.transaction(immediate=True) as conn:
            row = conn.execute(
                "SELECT status FROM credit_ledger WHERE reservation_id = ?",
                (reservation_id,),
            ).fetchone()
            if row is None:
                raise CreditGovernorError(f"Reservation '{reservation_id}' not found")
            current_status = str(row["status"])
            if current_status != "RESERVED":
                raise CreditGovernorError(
                    f"Cannot settle live download for reservation '{reservation_id}' in state "
                    f"'{current_status}' (requires live 'RESERVED' lease)"
                )
            cur = conn.execute(
                """
                UPDATE credit_ledger
                SET status = 'COMMITTED', actual_credits = ?, updated_at = ?
                WHERE reservation_id = ?
                  AND status = 'RESERVED'
                """,
                (actual_credits, now, reservation_id),
            )
            if cur.rowcount != 1:
                raise CreditGovernorError(
                    f"Reservation '{reservation_id}' lost RESERVED lease during settlement"
                )
            self._update_intent_step_status(
                conn,
                reservation_id,
                status="COMMITTED",
                now_iso=now,
                extra={"actual_credits": actual_credits},
            )

    def mark_unknown_outcome(
        self,
        reservation_id: str,
        *,
        reason: str = "dispatch_outcome_unknown",
        remote_job_id: str | None = None,
        reported_credits: int | None = None,
    ) -> None:
        """Transition a RESERVED row fail-closed into UNKNOWN_OUTCOME (counts toward caps)."""
        if reported_credits is not None and reported_credits < 0:
            raise ValueError("reported_credits must be non-negative")
        now = utc_now_iso()
        with self.db.transaction(immediate=True) as conn:
            row = conn.execute(
                "SELECT status, est_credits FROM credit_ledger WHERE reservation_id = ?",
                (reservation_id,),
            ).fetchone()
            if row is None:
                raise CreditGovernorError(f"Reservation '{reservation_id}' not found")
            current_status = str(row["status"])
            current_est = int(row["est_credits"])
            if current_status not in {"RESERVED", "UNKNOWN_OUTCOME"}:
                raise CreditGovernorError(
                    f"Cannot mark reservation '{reservation_id}' UNKNOWN_OUTCOME "
                    f"from state '{current_status}'"
                )
            effective_est = (
                max(current_est, int(reported_credits))
                if reported_credits is not None
                else current_est
            )
            conn.execute(
                """
                UPDATE credit_ledger
                SET status = 'UNKNOWN_OUTCOME', est_credits = ?, updated_at = ?
                WHERE reservation_id = ?
                """,
                (effective_est, now, reservation_id),
            )
            extra: dict[str, Any] = {"reason": reason, "marked_unknown_at": now}
            if remote_job_id is not None:
                extra["remote_job_id"] = remote_job_id
            if reported_credits is not None:
                extra["reported_credits"] = int(reported_credits)
            self._update_intent_step_status(
                conn,
                reservation_id,
                status="UNKNOWN_OUTCOME",
                now_iso=now,
                extra=extra,
            )
            conn.execute(
                """
                INSERT INTO audit_log(actor, action, target, detail_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    "system",
                    "credit_mark_unknown_outcome",
                    reservation_id,
                    json.dumps(
                        {
                            "reason": reason,
                            "est_credits": effective_est,
                            "reported_credits": reported_credits,
                            "remote_job_id": remote_job_id,
                        },
                        sort_keys=True,
                        ensure_ascii=False,
                    ),
                    now,
                ),
            )

    def commit(self, reservation_id: str, actual_credits: int) -> None:
        """Finalize a RESERVED or UNKNOWN_OUTCOME ledger entry (idempotent if already COMMITTED)."""
        if actual_credits < 0:
            raise ValueError("actual_credits must be non-negative")
        now = utc_now_iso()
        reaped_recovery = False
        already_committed_mismatch = False
        with self.db.transaction(immediate=True) as conn:
            row = conn.execute(
                "SELECT provider, status, actual_credits FROM credit_ledger "
                "WHERE reservation_id = ?",
                (reservation_id,),
            ).fetchone()
            if row is None:
                raise CreditGovernorError(f"Reservation '{reservation_id}' not found")
            if row["status"] == "COMMITTED":
                if row["actual_credits"] != actual_credits:
                    already_committed_mismatch = True
                break_committed = True
            else:
                break_committed = False
            if not break_committed:
                is_video_gen = str(row["provider"] or "").startswith(VIDEO_GEN_PROVIDER_PREFIX)
                if row["status"] == "RELEASED" and is_video_gen:
                    raise CreditGovernorError(
                        f"Cannot commit released video_gen reservation '{reservation_id}' "
                        "(already RELEASED; replacement dispatches rely on RELEASED being final)"
                    )
                if row["status"] == "RELEASED" and actual_credits > 0:
                    reaped_recovery = True
                elif row["status"] not in {"RESERVED", "UNKNOWN_OUTCOME"}:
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
                self._update_intent_step_status(
                    conn,
                    reservation_id,
                    status="COMMITTED",
                    now_iso=now,
                    extra={"actual_credits": actual_credits},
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
        if already_committed_mismatch:
            logger.warning(
                "Idempotent commit ignored differing actual_credits (%d) for '%s'",
                actual_credits,
                reservation_id,
            )
        if reaped_recovery:
            logger.warning(
                "Committed real spend (%d credits) on reaped reservation '%s'",
                actual_credits,
                reservation_id,
            )

    def release(self, reservation_id: str) -> None:
        """Release an unused/failed reservation from RESERVED or UNKNOWN_OUTCOME."""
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
            if row["status"] not in {"RESERVED", "UNKNOWN_OUTCOME"}:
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
            self._update_intent_step_status(
                conn,
                reservation_id,
                status="RELEASED",
                now_iso=now,
            )

    def reconcile_stale_reservations(
        self,
        ttl_seconds: int = 300,
        *,
        exclude_job_ids: set[str] | None = None,
        video_gen_stale_ttl_s: int = VIDEO_GEN_STALE_TTL_SECONDS,
    ) -> int:
        """Reconcile stale RESERVED rows; video_gen WAI intents respect heartbeats & fail closed."""
        if ttl_seconds < 0:
            raise ValueError("ttl_seconds must be >= 0")
        if video_gen_stale_ttl_s < 0:
            raise ValueError("video_gen_stale_ttl_s must be >= 0")
        with self._reconcile_lock:
            self._last_reconcile_mono = time.monotonic()
            excluded = set(self._active_job_ids)
        if exclude_job_ids:
            excluded.update(exclude_job_ids)

        now_dt = datetime.now(UTC)
        now_iso = now_dt.isoformat()
        query_ttl = min(ttl_seconds, video_gen_stale_ttl_s)
        query_cutoff_iso = (now_dt - timedelta(seconds=query_ttl)).isoformat()
        legacy_cutoff_iso = (now_dt - timedelta(seconds=ttl_seconds)).isoformat()
        transitioned = 0
        with self.db.transaction(immediate=True) as conn:
            rows = conn.execute(
                """
                SELECT reservation_id, project_id, provider, est_credits, created_at
                FROM credit_ledger
                WHERE status = 'RESERVED'
                  AND created_at < ?
                """,
                (query_cutoff_iso,),
            ).fetchall()
            for row in rows:
                res_id = str(row["reservation_id"])
                proj_id = str(row["project_id"] or "")
                if res_id in excluded or proj_id in excluded or f"vg:{res_id}" in excluded:
                    continue

                provider = str(row["provider"] or "")
                step_rows = conn.execute(
                    "SELECT step_key, payload_json, updated_at FROM job_steps "
                    "WHERE job_id = ? AND stage = ?",
                    (f"vg:{res_id}", VIDEO_GEN_INTENT_STAGE),
                ).fetchall()

                if step_rows or provider.startswith(VIDEO_GEN_PROVIDER_PREFIX):
                    payload: dict[str, Any] = {}
                    has_fresh_hb = False
                    for step_row in step_rows:
                        step_payload: dict[str, Any] = {}
                        if step_row["payload_json"]:
                            try:
                                parsed = json.loads(step_row["payload_json"])
                                if isinstance(parsed, dict):
                                    step_payload = parsed
                            except ValueError:
                                step_payload = {}
                        if not payload and step_payload:
                            payload = step_payload
                        hb_dt = _parse_iso_dt(step_payload.get("heartbeat_at")) or _parse_iso_dt(
                            step_row["updated_at"]
                        )
                        if (
                            hb_dt is not None
                            and (now_dt - hb_dt).total_seconds()
                            < VIDEO_GEN_HEARTBEAT_FRESH_SECONDS
                        ):
                            has_fresh_hb = True
                            break

                    # Skip if cross-process heartbeat is fresh (<120s)
                    if has_fresh_hb:
                        continue

                    # Skip if still within video_gen TTL
                    created_dt = _parse_iso_dt(row["created_at"])
                    if (
                        created_dt is not None
                        and (now_dt - created_dt).total_seconds() <= video_gen_stale_ttl_s
                    ):
                        continue

                    # Fail closed to UNKNOWN_OUTCOME (NEVER RELEASED)
                    cur = conn.execute(
                        """
                        UPDATE credit_ledger
                        SET status = 'UNKNOWN_OUTCOME', updated_at = ?
                        WHERE reservation_id = ?
                          AND status = 'RESERVED'
                        """,
                        (now_iso, res_id),
                    )
                    if cur.rowcount:
                        transitioned += int(cur.rowcount)
                        self._update_intent_step_status(
                            conn,
                            res_id,
                            status="UNKNOWN_OUTCOME",
                            now_iso=now_iso,
                            extra={
                                "previous_intent_status": payload.get("status"),
                                "reason": "stale_dispatch_in_flight",
                            },
                        )
                        conn.execute(
                            """
                            INSERT INTO audit_log(actor, action, target, detail_json, created_at)
                            VALUES (?, ?, ?, ?, ?)
                            """,
                            (
                                "system",
                                "reconcile_stale_video_gen_unknown",
                                res_id,
                                json.dumps(
                                    {
                                        "provider": provider,
                                        "est_credits": int(row["est_credits"]),
                                        "previous_intent_status": payload.get("status"),
                                    },
                                    sort_keys=True,
                                    ensure_ascii=False,
                                ),
                                now_iso,
                            ),
                        )
                    continue

                # Legacy non-video_gen reservation: enforce full ttl_seconds cutoff before RELEASED
                if str(row["created_at"]) >= legacy_cutoff_iso:
                    continue
                cur = conn.execute(
                    """
                    UPDATE credit_ledger
                    SET status = 'RELEASED', actual_credits = 0, updated_at = ?
                    WHERE reservation_id = ?
                      AND status = 'RESERVED'
                    """,
                    (now_iso, res_id),
                )
                transitioned += int(cur.rowcount)
        return transitioned

    def reconcile_unknown_outcomes(
        self,
        ttl_seconds: int = 1800,
        *,
        exclude_job_ids: set[str] | None = None,
    ) -> int:
        """Fail-closed commit UNKNOWN_OUTCOME rows older than ttl_seconds with audit_log."""
        if ttl_seconds < 0:
            raise ValueError("ttl_seconds must be >= 0")
        with self._reconcile_lock:
            excluded = set(self._active_job_ids)
        if exclude_job_ids:
            excluded.update(exclude_job_ids)
        now_dt = datetime.now(UTC)
        now_iso = now_dt.isoformat()
        cutoff_iso = (now_dt - timedelta(seconds=ttl_seconds)).isoformat()
        committed = 0
        with self.db.transaction(immediate=True) as conn:
            rows = conn.execute(
                """
                SELECT reservation_id, project_id, provider, est_credits
                FROM credit_ledger
                WHERE status = 'UNKNOWN_OUTCOME'
                  AND updated_at < ?
                """,
                (cutoff_iso,),
            ).fetchall()
            for row in rows:
                res_id = str(row["reservation_id"])
                proj_id = str(row["project_id"] or "")
                if res_id in excluded or proj_id in excluded or f"vg:{res_id}" in excluded:
                    continue

                step_rows = conn.execute(
                    "SELECT payload_json, updated_at FROM job_steps "
                    "WHERE job_id = ? AND stage = ?",
                    (f"vg:{res_id}", VIDEO_GEN_INTENT_STAGE),
                ).fetchall()
                has_fresh_hb = False
                for step_row in step_rows:
                    step_payload: dict[str, Any] = {}
                    if step_row["payload_json"]:
                        try:
                            parsed = json.loads(step_row["payload_json"])
                            if isinstance(parsed, dict):
                                step_payload = parsed
                        except ValueError:
                            step_payload = {}
                    hb_dt = _parse_iso_dt(step_payload.get("heartbeat_at")) or _parse_iso_dt(
                        step_row["updated_at"]
                    )
                    if (
                        hb_dt is not None
                        and (now_dt - hb_dt).total_seconds()
                        < VIDEO_GEN_HEARTBEAT_FRESH_SECONDS
                    ):
                        has_fresh_hb = True
                        break
                if has_fresh_hb:
                    continue

                est = int(row["est_credits"])
                cur = conn.execute(
                    """
                    UPDATE credit_ledger
                    SET status = 'COMMITTED', actual_credits = ?, updated_at = ?
                    WHERE reservation_id = ?
                      AND status = 'UNKNOWN_OUTCOME'
                    """,
                    (est, now_iso, res_id),
                )
                if cur.rowcount:
                    committed += int(cur.rowcount)
                    self._update_intent_step_status(
                        conn,
                        res_id,
                        status="COMMITTED_FAIL_CLOSED",
                        now_iso=now_iso,
                        extra={"actual_credits": est, "reconciled_at": now_iso},
                    )
                    conn.execute(
                        """
                        INSERT INTO audit_log(actor, action, target, detail_json, created_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            "system",
                            "reconcile_unknown_outcome_fail_closed",
                            res_id,
                            json.dumps(
                                {
                                    "project_id": str(row["project_id"]),
                                    "provider": str(row["provider"]),
                                    "actual_credits": est,
                                    "ttl_seconds": ttl_seconds,
                                },
                                sort_keys=True,
                                ensure_ascii=False,
                            ),
                            now_iso,
                        ),
                    )
        return committed

    def reconcile_operator_unknown(
        self,
        step_id: str,
        resolution: Literal["release", "commit"],
        evidence_ref: str,
        operator_id: str,
        actual_usd: Decimal | None = None,
    ) -> dict[str, Any]:
        """Explicit operator reconciliation of an UNKNOWN_OUTCOME row with audit trail."""
        cleaned_step = step_id.strip()
        if not cleaned_step:
            raise ValueError("step_id must be non-empty")
        reservation_id = (
            cleaned_step[3:] if cleaned_step.startswith("vg:") else cleaned_step
        )
        cleaned_evidence = evidence_ref.strip()
        if not cleaned_evidence:
            raise ValueError("evidence_ref must be non-empty")
        cleaned_operator = operator_id.strip()
        if not cleaned_operator:
            raise ValueError("operator_id must be non-empty")
        if resolution not in {"release", "commit"}:
            raise ValueError(f"Unsupported resolution: {resolution!r}")
        if actual_usd is not None and (not actual_usd.is_finite() or actual_usd < 0):
            raise ValueError("actual_usd must be finite and non-negative")

        now_iso = utc_now_iso()
        with self.db.transaction(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM credit_ledger WHERE reservation_id = ?",
                (reservation_id,),
            ).fetchone()
            if row is None:
                raise CreditGovernorError(f"Reservation '{reservation_id}' not found")
            current_status = str(row["status"])
            provisional_fail_closed = False
            if current_status == "COMMITTED":
                step_rows = conn.execute(
                    "SELECT payload_json FROM job_steps WHERE job_id = ? AND stage = ?",
                    (f"vg:{reservation_id}", VIDEO_GEN_INTENT_STAGE),
                ).fetchall()
                for step_row in step_rows:
                    if not step_row["payload_json"]:
                        continue
                    try:
                        step_payload = json.loads(step_row["payload_json"])
                        if (
                            isinstance(step_payload, dict)
                            and step_payload.get("status") == "COMMITTED_FAIL_CLOSED"
                        ):
                            provisional_fail_closed = True
                            break
                    except json.JSONDecodeError:
                        continue
            if current_status != "UNKNOWN_OUTCOME" and not provisional_fail_closed:
                raise CreditGovernorError(
                    f"Reservation '{reservation_id}' is in state '{current_status}', "
                    "expected 'UNKNOWN_OUTCOME' or provisional 'COMMITTED_FAIL_CLOSED'"
                )
            if resolution == "release":
                new_status = "RELEASED"
                actual_credits = 0
            else:
                new_status = "COMMITTED"
                actual_credits = (
                    usd_to_canonical_credits(actual_usd)
                    if actual_usd is not None
                    else int(row["est_credits"])
                )
            conn.execute(
                """
                UPDATE credit_ledger
                SET status = ?, actual_credits = ?, updated_at = ?
                WHERE reservation_id = ?
                """,
                (new_status, actual_credits, now_iso, reservation_id),
            )
            self._update_intent_step_status(
                conn,
                reservation_id,
                status=f"OPERATOR_{new_status}",
                now_iso=now_iso,
                extra={
                    "operator_id": cleaned_operator,
                    "evidence_ref": cleaned_evidence,
                    "actual_credits": actual_credits,
                    "actual_usd": str(actual_usd) if actual_usd is not None else None,
                },
            )
            conn.execute(
                """
                INSERT INTO audit_log(actor, action, target, detail_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    cleaned_operator,
                    f"operator_reconcile_unknown_{resolution}",
                    reservation_id,
                    json.dumps(
                        {
                            "step_id": cleaned_step,
                            "resolution": resolution,
                            "new_status": new_status,
                            "actual_credits": actual_credits,
                            "actual_usd": str(actual_usd) if actual_usd is not None else None,
                            "evidence_ref": cleaned_evidence,
                        },
                        sort_keys=True,
                        ensure_ascii=False,
                    ),
                    now_iso,
                ),
            )
            return {
                "reservation_id": reservation_id,
                "previous_status": current_status,
                "status": new_status,
                "actual_credits": actual_credits,
                "operator_id": cleaned_operator,
                "evidence_ref": cleaned_evidence,
                "updated_at": now_iso,
            }

    def get_reservation(self, reservation_id: str) -> dict[str, Any] | None:
        """Fetch a single credit ledger record by reservation_id."""
        with self.db.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM credit_ledger WHERE reservation_id = ?",
                (reservation_id,),
            ).fetchone()
            return dict(row) if row else None

    def is_confirmed_committed(self, reservation_id: str) -> bool:
        """Return True iff reservation is COMMITTED and NOT provisional COMMITTED_FAIL_CLOSED."""
        with self.db.read_connection() as conn:
            row = conn.execute(
                "SELECT status FROM credit_ledger WHERE reservation_id = ?",
                (reservation_id,),
            ).fetchone()
            if row is None or str(row["status"]) != "COMMITTED":
                return False
            step_rows = conn.execute(
                "SELECT payload_json FROM job_steps WHERE job_id = ? AND stage = ?",
                (f"vg:{reservation_id}", VIDEO_GEN_INTENT_STAGE),
            ).fetchall()
            for step_row in step_rows:
                if not step_row["payload_json"]:
                    continue
                try:
                    payload = json.loads(step_row["payload_json"])
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict) and payload.get("status") == "COMMITTED_FAIL_CLOSED":
                    return False
            return True
