"""Tests for Database, CreditLedger, CAS, and ResourceGovernor."""

from __future__ import annotations

import asyncio
import io
import json
import math
import os
import shutil
import sqlite3
import struct
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from persiancraft.core.cas import (
    ContentAddressableStore,
    build_semantic_audio_blocks,
    compute_audio_cache_key,
)
from persiancraft.core.db import Database
from persiancraft.core.domain import AudioConfigSpec, BeatSpec, ProjectMeta, ProjectSpecV1
from persiancraft.core.governor import (
    InsufficientResourcesError,
    ResourceGovernor,
    ResourceSnapshot,
    probe_resources,
)
from persiancraft.core.ledger import (
    CreditLedger,
    KillSwitchActiveError,
    QuotaCapExceededError,
    estimate_sfx_credits,
    estimate_tts_credits,
)
from persiancraft.core.settings import Settings


def _make_settings(tmp_path: Path, **overrides: object) -> Settings:
    return Settings(
        base_dir=tmp_path,
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        env="test",
        **overrides,  # type: ignore[arg-type]
    )


def _make_sample_project(
    hook_text: str = "آیا می‌دانستید این ترفند سرعت شما را دو برابر می‌کند؟",
) -> ProjectSpecV1:
    beats = [
        BeatSpec(
            id="b0",
            index=0,
            is_hook=True,
            display_text=hook_text,
            tts_text=hook_text,
            speaker_id="narrator",
        ),
        BeatSpec(
            id="b1",
            index=1,
            display_text="اولین نکته خیلی ساده است.",
            tts_text="اولین نکته خیلی ساده است.",
            speaker_id="narrator",
        ),
        BeatSpec(
            id="b2",
            index=2,
            display_text="دومین نکته زمان شما را حفظ می‌کند.",
            tts_text="دومین نکته زمان شما را حفظ می‌کند.",
            speaker_id="narrator",
        ),
        BeatSpec(
            id="b3",
            index=3,
            display_text="سومین نکته کیفیت خروجی را بالا می‌برد.",
            tts_text="سومین نکته کیفیت خروجی را بالا می‌برد.",
            speaker_id="narrator",
        ),
        BeatSpec(
            id="b4",
            index=4,
            display_text="مهمان: این بخش واقعا کاربردی بود.",
            tts_text="این بخش واقعا کاربردی بود.",
            speaker_id="guest",
            voice_id_override="voice_guest_01",
        ),
        BeatSpec(
            id="b5",
            index=5,
            display_text="مهمان: حتما امتحانش کنید.",
            tts_text="حتما امتحانش کنید.",
            speaker_id="guest",
            voice_id_override="voice_guest_01",
        ),
        BeatSpec(
            id="b6",
            index=6,
            display_text="برای ویدیوهای بیشتر سابسکرایب کنید.",
            tts_text="برای ویدیوهای بیشتر سابسکرایب کنید.",
            speaker_id="narrator",
        ),
    ]
    return ProjectSpecV1(
        project_meta=ProjectMeta(id="proj_01", title="Test Persian Short", lang="fa"),
        beats=beats,
        audio_config=AudioConfigSpec(
            voice_id="voice_narrator_01",
            model_id="eleven_v4_turbo",
            pronunciation_dict_version="v1",
            seed=42,
        ),
    )


# ----------------------------------------------------------------------
# Database tests
# ----------------------------------------------------------------------
def test_database_wal_migrations_crud_and_online_backup(tmp_path: Path) -> None:
    db = Database(tmp_path / "data" / "persiancraft.db")
    assert db.get_schema_version() == 3

    conn = db.connect()
    try:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        foreign_keys = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
    finally:
        conn.close()

    assert str(journal_mode).lower() == "wal"
    assert int(foreign_keys) == 1
    expected_tables = {
        "schema_migrations",
        "projects",
        "brand_kits",
        "ad_campaigns",
        "overlay_templates",
        "pron_dict",
        "media_blobs",
        "credit_ledger",
        "job_steps",
        "analytics_snapshots",
        "system_flags",
        "audit_log",
    }
    assert expected_tables.issubset(tables)

    # CRUD roundtrips
    proj = db.upsert_project("p1", "Demo", "DRAFT", '{"v": 1}', brand_kit_id="bk1")
    assert proj["title"] == "Demo"
    assert db.get_project("p1") is not None
    assert len(db.list_projects(status="DRAFT")) == 1

    db.upsert_brand_kit("bk1", "Main Channel", '{"id": "bk1"}')
    assert db.get_brand_kit("bk1")["name"] == "Main Channel"

    db.upsert_ad_campaign("ad1", "Spring Promo", "Acme", True, '{"id": "ad1"}')
    assert len(db.list_ad_campaigns(enabled_only=True)) == 1

    db.upsert_overlay_template("ov1", "Badge", "watermark", '{"id": "ov1"}')
    assert len(db.list_overlay_templates(layer_type="watermark")) == 1

    db.upsert_pron_entry("Claude", "alias", "کلود", lang="fa")
    assert db.get_pron_entry("Claude")["replacement"] == "کلود"

    db.set_flag("maintenance", {"enabled": False})
    assert db.get_flag("maintenance") == {"enabled": False}

    db.append_audit_log("admin", "create_project", target="p1", detail={"ok": True})
    assert len(db.list_audit_logs()) == 1

    # WAL checkpoint
    busy, _log_frames, _ckpt_frames = db.wal_checkpoint("TRUNCATE")
    assert busy == 0

    # Online backup + 7-day rotation
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stale_backup = backup_dir / "persiancraft-backup-20200101-000000-000000.db"
    stale_backup.write_bytes(b"old")
    old_mtime = time.time() - (10 * 86400)
    os.utime(stale_backup, (old_mtime, old_mtime))

    fresh_backup = db.online_backup(backup_dir, retain_days=7)
    assert fresh_backup.is_file()
    assert not stale_backup.exists()

    # Verify backup DB integrity and data
    bconn = sqlite3.connect(str(fresh_backup))
    try:
        row = bconn.execute("SELECT title FROM projects WHERE id = 'p1'").fetchone()
        assert row is not None and row[0] == "Demo"
    finally:
        bconn.close()


# ----------------------------------------------------------------------
# CreditLedger tests
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    ("model_id", "chars", "promo_mult", "expected"),
    [
        ("eleven_v4", 100, 1.0, 100),
        ("eleven_v4_turbo", 100, 1.0, 50),
        ("eleven_v3", 101, 1.0, 101),
        ("eleven_v3_conversational", 101, 1.0, 51),
        ("eleven_multilingual_v2", 80, 1.0, 80),
        ("eleven_flash_v2_5", 80, 0.5, 20),
        ("eleven_turbo_v2_5", 100, 1.0, 50),
    ],
)
def test_elevenlabs_tts_credit_rate_table(
    model_id: str, chars: int, promo_mult: float, expected: int
) -> None:
    assert estimate_tts_credits("a" * chars, model_id, promo_mult=promo_mult) == expected


@pytest.mark.parametrize(
    ("duration_s", "promo_mult", "expected"),
    [
        (1.0, 1.0, 40),
        (2.5, 1.0, 100),
        (4.9, 1.0, 196),
        (5.0, 1.0, 200),
        (12.0, 1.0, 200),
        (None, 1.0, 200),
        (3.0, 0.5, 60),
        (None, 0.5, 100),
    ],
)
def test_elevenlabs_sfx_credit_break_even(
    duration_s: float | None, promo_mult: float, expected: int
) -> None:
    assert estimate_sfx_credits(duration_s, promo_mult=promo_mult) == expected


def test_credit_ledger_preflight_kill_switch_and_caps(tmp_path: Path) -> None:
    settings = _make_settings(
        tmp_path,
        max_chars_per_request=200,
        max_credits_per_job=150,
        daily_credit_cap=250,
    )
    db = Database(settings.resolved_db_path())
    ledger = CreditLedger(db, settings)

    spec = _make_sample_project()
    blocks = build_semantic_audio_blocks(spec)
    cached_keys = {blocks[1].cache_key}

    preflight = ledger.estimate_project_preflight(blocks, cached_keys)
    assert preflight["can_proceed"] is True
    assert preflight["cached_count"] == 1
    assert preflight["uncached_count"] == len(blocks) - 1
    assert preflight["saved_credits"] > 0
    assert preflight["total_estimated_credits"] > 0

    # Reserve -> commit lifecycle
    res1 = ledger.reserve("p1", "hash1", "elevenlabs_rest", "eleven_v4_turbo", 100, 180)
    assert ledger.daily_spent_or_reserved() == 100
    ledger.commit(res1, actual_credits=90)
    assert ledger.daily_spent_or_reserved() == 90

    # Reserve -> release returns credits to rolling cap
    res2 = ledger.reserve("p2", "hash2", "elevenlabs_rest", "eleven_v4_turbo", 120, 180)
    assert ledger.daily_spent_or_reserved() == 210
    ledger.release(res2)
    assert ledger.daily_spent_or_reserved() == 90

    # max_chars_per_request enforcement
    with pytest.raises(QuotaCapExceededError):
        ledger.reserve("p3", "hash3", "elevenlabs_rest", "eleven_v4_turbo", 50, 201)

    # max_credits_per_job enforcement (cumulative on same project)
    with pytest.raises(QuotaCapExceededError):
        ledger.reserve("p1", "hash4", "elevenlabs_rest", "eleven_v4_turbo", 61, 100)

    # daily_credit_cap enforcement (90 used + 170 > 250)
    res3 = ledger.reserve("p4", "hash5", "elevenlabs_rest", "eleven_v4_turbo", 150, 150)
    ledger.commit(res3, actual_credits=150)
    assert ledger.daily_spent_or_reserved() == 240
    with pytest.raises(QuotaCapExceededError):
        ledger.reserve("p5", "hash6", "elevenlabs_rest", "eleven_v4_turbo", 11, 20)

    # Kill-switch via DB flag
    ledger.set_kill_switch(True)
    assert ledger.is_kill_switch_active() is True
    preflight_blocked = ledger.estimate_project_preflight(blocks, set())
    assert preflight_blocked["can_proceed"] is False
    assert any("kill_switch" in r for r in preflight_blocked["reasons"])
    with pytest.raises(KillSwitchActiveError):
        ledger.reserve("p6", "hash7", "elevenlabs_rest", "eleven_v4_turbo", 5, 10)

    # Kill-switch via Settings overrides even when DB flag is False
    ledger.set_kill_switch(False)
    assert ledger.is_kill_switch_active() is False
    settings_ks = _make_settings(tmp_path, synthesis_kill_switch=True)
    ledger_ks = CreditLedger(db, settings_ks)
    assert ledger_ks.is_kill_switch_active() is True
    with pytest.raises(KillSwitchActiveError):
        ledger_ks.reserve("p6", "hash8", "elevenlabs_rest", "eleven_v4_turbo", 5, 10)


def test_credit_ledger_rolling_24h_and_atomic_concurrency(tmp_path: Path) -> None:
    settings = _make_settings(
        tmp_path,
        max_chars_per_request=500,
        max_credits_per_job=500,
        daily_credit_cap=300,
    )
    db = Database(settings.resolved_db_path())
    ledger = CreditLedger(db, settings)

    # Insert an entry older than 24h directly; should NOT count toward rolling 24h cap
    old_ts = (datetime.now(UTC) - timedelta(hours=25)).isoformat()
    with db.transaction(immediate=True) as conn:
        conn.execute(
            """
            INSERT INTO credit_ledger(
                reservation_id, project_id, block_hash, provider, model_id,
                est_credits, actual_credits, status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'COMMITTED', ?, ?)
            """,
            ("res_old", "p_old", "h_old", "elevenlabs_rest", "eleven_v4", 290, 290, old_ts, old_ts),
        )
    assert ledger.daily_spent_or_reserved() == 0

    # 8 concurrent threads each trying to reserve 100 credits against cap=300 -> exactly 3 succeed
    def _try_reserve(idx: int) -> bool:
        try:
            ledger.reserve(f"proj_{idx}", f"h_{idx}", "elevenlabs_rest", "eleven_v4", 100, 100)
            return True
        except QuotaCapExceededError:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(_try_reserve, range(8)))

    assert sum(outcomes) == 3
    assert ledger.daily_spent_or_reserved() == 300


def test_credit_ledger_reconcile_stale_and_preflight_project_used(tmp_path: Path) -> None:
    settings = _make_settings(
        tmp_path,
        max_chars_per_request=500,
        max_credits_per_job=150,
        daily_credit_cap=500,
    )
    db = Database(settings.resolved_db_path())
    ledger = CreditLedger(db, settings)

    # Create a stale RESERVED row (> 300s old), a fresh RESERVED row, and a stale COMMITTED row
    res_stale = ledger.reserve(
        "proj_stale", "h_stale", "elevenlabs_rest", "eleven_turbo_v2_5", 60, 120
    )
    res_fresh = ledger.reserve(
        "proj_fresh", "h_fresh", "elevenlabs_rest", "eleven_turbo_v2_5", 40, 80
    )
    res_committed = ledger.reserve(
        "proj_done", "h_done", "elevenlabs_rest", "eleven_turbo_v2_5", 50, 100
    )
    ledger.commit(res_committed, actual_credits=50)

    old_ts = (datetime.now(UTC) - timedelta(seconds=600)).isoformat()
    with db.transaction(immediate=True) as conn:
        conn.execute(
            "UPDATE credit_ledger SET created_at = ?, updated_at = ? "
            "WHERE reservation_id IN (?, ?)",
            (old_ts, old_ts, res_stale, res_committed),
        )

    assert ledger.daily_spent_or_reserved() == 150
    released_count = ledger.reconcile_stale_reservations(ttl_seconds=300)
    assert released_count == 1
    assert ledger.get_reservation(res_stale)["status"] == "RELEASED"  # type: ignore[index]
    assert ledger.get_reservation(res_fresh)["status"] == "RESERVED"  # type: ignore[index]
    assert ledger.get_reservation(res_committed)["status"] == "COMMITTED"  # type: ignore[index]
    assert ledger.daily_spent_or_reserved() == 90

    # Preflight with project_id includes prior spend/reservations against max_credits_per_job
    spec = _make_sample_project()
    blocks = build_semantic_audio_blocks(spec)
    # Spend 120 credits on proj_01 already -> remaining job budget is 30
    res_prior = ledger.reserve("proj_01", "h_prior", "elevenlabs_rest", "eleven_v4_turbo", 120, 120)
    ledger.commit(res_prior, actual_credits=120)

    preflight_no_pid = ledger.estimate_project_preflight(blocks, set())
    assert preflight_no_pid["can_proceed"] is True
    assert preflight_no_pid["project_used_credits"] == 0

    preflight_with_pid = ledger.estimate_project_preflight(blocks, set(), project_id="proj_01")
    assert preflight_with_pid["can_proceed"] is False
    assert preflight_with_pid["project_used_credits"] == 120
    assert any("max_credits_per_job" in r for r in preflight_with_pid["reasons"])


# ----------------------------------------------------------------------
# CAS & Semantic AudioBlock tests
# ----------------------------------------------------------------------
def test_semantic_audio_blocks_hook_isolation_and_ab_invariance() -> None:
    spec_a = _make_sample_project(hook_text="هوک الف: این اشتباه باعث هدر رفتن زمان شماست!")
    spec_b = _make_sample_project(hook_text="هوک ب: فقط در سی ثانیه این روش را یاد بگیرید!")

    blocks_a = build_semantic_audio_blocks(spec_a, max_body_beats_per_block=3)
    blocks_b = build_semantic_audio_blocks(spec_b, max_body_beats_per_block=3)

    # Block 0 is strictly isolated Hook
    assert blocks_a[0].block_index == 0
    assert blocks_a[0].is_hook_block is True
    assert blocks_a[0].beat_ids == ["b0"]

    # Body blocks split cleanly by speaker/voice change:
    # Block 1: b1, b2, b3 (narrator)
    # Block 2: b4, b5 (guest / voice_guest_01)
    # Block 3: b6 (narrator)
    assert [b.beat_ids for b in blocks_a[1:]] == [["b1", "b2", "b3"], ["b4", "b5"], ["b6"]]
    assert blocks_a[2].speaker_id == "guest"
    assert blocks_a[2].voice_id == "voice_guest_01"

    # Hook A/B invariance: Hook cache_key changed, ALL Body cache_keys are 100% identical!
    assert blocks_a[0].cache_key != blocks_b[0].cache_key
    assert [b.cache_key for b in blocks_a[1:]] == [b.cache_key for b in blocks_b[1:]]


def test_compute_audio_cache_key_canonical_determinism() -> None:
    k1 = compute_audio_cache_key(
        text_norm="سلام دنیا",
        voice_id="v1",
        model_id="eleven_v4_turbo",
        voice_settings={"stability": 0.45, "similarity_boost": 0.78},
        pronunciation_dict_ver="v1",
        output_format="flac",
        lang="fa",
        seed=42,
    )
    k2 = compute_audio_cache_key(
        text_norm="سلام دنیا",
        voice_id="v1",
        model_id="eleven_v4_turbo",
        voice_settings={"similarity_boost": 0.78, "stability": 0.45},
        pronunciation_dict_ver="v1",
        output_format="flac",
        lang="fa",
        seed=42,
    )
    k3 = compute_audio_cache_key(
        text_norm="سلام دنیا",
        voice_id="v1",
        model_id="eleven_v4_turbo",
        voice_settings={"stability": 0.45, "similarity_boost": 0.78},
        pronunciation_dict_ver="v2",
        output_format="flac",
        lang="fa",
        seed=42,
    )
    assert k1 == k2
    assert len(k1) == 64
    assert k1 != k3

    # voice_provider separates local preview from paid cloud CAS
    k_local = compute_audio_cache_key(
        text_norm="سلام دنیا",
        voice_id="v1",
        model_id="eleven_v4_turbo",
        voice_settings={"stability": 0.45, "similarity_boost": 0.78},
        pronunciation_dict_ver="v1",
        output_format="flac",
        lang="fa",
        seed=42,
        voice_provider="tiny_ava_v2",
    )
    assert k1 != k_local

    # build_semantic_audio_blocks separates keys on voice_provider, stereo_pan, environment_id
    spec_cloud = _make_sample_project()
    spec_local = _make_sample_project()
    spec_local.audio_config.voice_provider = "tiny_ava_v2"
    spec_pan = _make_sample_project()
    spec_pan.audio_config.stereo_pan = -0.35
    spec_env = _make_sample_project()
    spec_env.audio_config.environment_id = "studio_room_v1"

    keys_cloud = [b.cache_key for b in build_semantic_audio_blocks(spec_cloud)]
    keys_local = [b.cache_key for b in build_semantic_audio_blocks(spec_local)]
    keys_pan = [b.cache_key for b in build_semantic_audio_blocks(spec_pan)]
    keys_env = [b.cache_key for b in build_semantic_audio_blocks(spec_env)]
    assert keys_cloud != keys_local
    assert keys_cloud != keys_pan
    assert keys_cloud != keys_env


def test_cas_put_atomic_and_gc_never_deletes_pinned(tmp_path: Path) -> None:
    db = Database(tmp_path / "data" / "persiancraft.db")
    cas = ContentAddressableStore(tmp_path / "assets" / "audio_cas", db)

    k_pinned = "a" * 64
    k_unpinned_old = "b" * 64
    k_unpinned_fresh = "c" * 64

    cas.put_atomic(
        k_pinned,
        b"fLaC_pinned_audio",
        {"words": [{"word": "سلام", "start_ms": 0, "end_ms": 400}]},
        {"model_id": "eleven_v4_turbo"},
        ext="flac",
        pinned=True,
    )
    cas.put_atomic(
        k_unpinned_old,
        b"fLaC_old_temp_audio",
        {"words": []},
        {"model_id": "eleven_v4_turbo"},
        ext="flac",
        pinned=False,
    )
    cas.put_atomic(
        k_unpinned_fresh,
        b"fLaC_fresh_temp_audio",
        {"words": []},
        {"model_id": "eleven_v4_turbo"},
        ext="flac",
        pinned=False,
    )

    assert cas.has(k_pinned) is True
    entry = cas.get_entry(k_pinned)
    assert entry is not None
    assert entry["audio_path"].read_bytes() == b"fLaC_pinned_audio"
    assert entry["alignment"]["words"][0]["word"] == "سلام"
    assert entry["pinned"] is True

    # Ensure no leftover .tmp_* files from atomic replacement
    assert list(cas.cas_dir.rglob(".tmp_*")) == []

    # Backdate BOTH k_pinned and k_unpinned_old by 30 days
    thirty_days_ago = (datetime.now(UTC) - timedelta(days=30)).isoformat()
    with db.transaction(immediate=True) as conn:
        conn.execute(
            "UPDATE media_blobs SET last_used_at = ?, ref_count = 0 WHERE sha256 IN (?, ?)",
            (thirty_days_ago, k_pinned, k_unpinned_old),
        )

    deleted = cas.gc_unreferenced(max_age_days=7)
    assert deleted == 1
    assert cas.has(k_pinned) is True  # Pinned blob MUST survive GC!
    assert cas.has(k_unpinned_old) is False
    assert cas.has(k_unpinned_fresh) is True


def test_cas_gc_unreferenced_atomic_delete_before_unlink(tmp_path: Path) -> None:
    db = Database(tmp_path / "data" / "persiancraft.db")
    cas = ContentAddressableStore(tmp_path / "assets" / "audio_cas", db)

    key = "d" * 64
    entry = cas.put_atomic(
        key,
        b"fLaC_race_test",
        {"words": []},
        {"provider": "tiny_ava_v2"},
        ext="flac",
        pinned=False,
        ref_count=0,
    )
    audio_path: Path = entry["audio_path"]
    align_path, meta_path = cas._sidecar_paths(key)
    assert audio_path.is_file() and align_path.is_file() and meta_path.is_file()

    # Backdate, then re-pin right before GC -> atomic DELETE affects 0 rows & disk files stay intact
    old_ts = (datetime.now(UTC) - timedelta(days=20)).isoformat()
    with db.transaction(immediate=True) as conn:
        conn.execute("UPDATE media_blobs SET last_used_at = ? WHERE sha256 = ?", (old_ts, key))

    assert cas.set_pinned(key, True) is True
    assert cas.gc_unreferenced(max_age_days=7) == 0
    assert audio_path.is_file() and align_path.is_file() and meta_path.is_file()

    # Unpin and run GC -> atomic DELETE succeeds first, then all 3 files unlinked
    assert cas.set_pinned(key, False) is True
    assert cas.gc_unreferenced(max_age_days=7) == 1
    assert db.get_media_blob(key) is None
    assert not audio_path.exists()
    assert not align_path.exists()
    assert not meta_path.exists()


def _make_sine_wav_bytes(
    *, sample_rate: int = 24000, duration_s: float = 0.5
) -> tuple[bytes, bytes]:
    n_samples = int(sample_rate * duration_s)
    samples = [
        int(14000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
        for i in range(n_samples)
    ]
    pcm_bytes = struct.pack(f"<{n_samples}h", *samples)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue(), pcm_bytes


def test_wave2_cas_flac_compression_for_wav_and_pcm_preserves_other_blobs(tmp_path: Path) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")

    from persiancraft.core.cas import encode_audio_to_flac_bytes

    wav_bytes, pcm_bytes = _make_sine_wav_bytes(sample_rate=24000, duration_s=0.5)
    assert wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE"

    # Direct encoder compresses WAV and raw pcm_24000 to genuine lossless RFC 9639 FLAC
    wav_enc = encode_audio_to_flac_bytes(wav_bytes)
    assert wav_enc is not None
    flac_from_wav, ext_w = wav_enc
    assert ext_w == "flac"
    assert flac_from_wav.startswith(b"fLaC")
    assert len(flac_from_wav) < len(wav_bytes)

    pcm_enc = encode_audio_to_flac_bytes(pcm_bytes, output_format="pcm_24000")
    assert pcm_enc is not None
    flac_from_pcm, ext_p = pcm_enc
    assert ext_p == "flac"
    assert flac_from_pcm.startswith(b"fLaC")
    assert len(flac_from_pcm) < len(pcm_bytes)

    # Already-FLAC, MP3, Opus, and synthetic test bytes return None (unmodified)
    assert encode_audio_to_flac_bytes(flac_from_wav) is None
    assert encode_audio_to_flac_bytes(b"fLaC_synthetic_stub") is None
    assert encode_audio_to_flac_bytes(b"ID3\x04\x00" + b"\x00" * 64) is None
    assert encode_audio_to_flac_bytes(b"OggS" + b"\x00" * 64) is None
    assert encode_audio_to_flac_bytes(b"A" * 100) is None

    db = Database(tmp_path / "data" / "flac_cas.db")
    try:
        cas = ContentAddressableStore(tmp_path / "assets" / "audio_cas", db)

        # 1. put_atomic auto-compresses genuine RIFF/WAVE -> .flac
        from persiancraft.providers.aligner.adapters import _flac_duration_ms

        k_wav = "1" * 64
        e_wav = cas.put_atomic(
            k_wav,
            wav_bytes,
            {"words": []},
            {"provider": "tiny_ava_v2"},
            ext="wav",
            pinned=True,
        )
        assert e_wav["audio_path"].suffix == ".flac"
        assert e_wav["audio_path"].read_bytes().startswith(b"fLaC")
        assert _flac_duration_ms(e_wav["audio_path"].read_bytes()[:42]) == 500
        assert e_wav["size_bytes"] < len(wav_bytes)
        assert e_wav["meta"]["ext"] == "flac"
        assert e_wav["meta"]["original_ext"] == "wav"
        assert e_wav["meta"]["flac_compressed"] is True

        # 2. put_atomic auto-compresses raw pcm_24000 -> .flac
        k_pcm = "2" * 64
        e_pcm = cas.put_atomic(
            k_pcm,
            pcm_bytes,
            {"words": []},
            {"provider": "elevenlabs_rest", "output_format": "pcm_24000"},
            ext="pcm",
            pinned=False,
        )
        assert e_pcm["audio_path"].suffix == ".flac"
        assert e_pcm["audio_path"].read_bytes().startswith(b"fLaC")
        assert _flac_duration_ms(e_pcm["audio_path"].read_bytes()[:42]) == 500
        assert e_pcm["meta"]["original_ext"] == "pcm"
        assert e_pcm["meta"]["flac_compressed"] is True

        # 3. auto_flac=False stores raw WAV untouched
        k_raw = "3" * 64
        e_raw = cas.put_atomic(
            k_raw,
            wav_bytes,
            {"words": []},
            {"provider": "tiny_ava_v2"},
            ext="wav",
            pinned=False,
            auto_flac=False,
        )
        assert e_raw["audio_path"].suffix == ".wav"
        assert e_raw["audio_path"].read_bytes() == wav_bytes
        assert "flac_compressed" not in e_raw["meta"]

        # 4. Synthetic and MP3 payloads pass through unchanged
        k_syn = "4" * 64
        e_syn = cas.put_atomic(k_syn, b"A" * 100, {}, {}, ext="wav", pinned=False)
        assert e_syn["audio_path"].suffix == ".wav"
        assert e_syn["audio_path"].read_bytes() == b"A" * 100

        k_mp3 = "5" * 64
        mp3_stub = b"ID3\x04\x00" + b"\x01" * 64
        e_mp3 = cas.put_atomic(k_mp3, mp3_stub, {}, {}, ext="mp3", pinned=False)
        assert e_mp3["audio_path"].suffix == ".mp3"
        assert e_mp3["audio_path"].read_bytes() == mp3_stub
    finally:
        db.close_all()


def test_wave2_cas_gc_unpin_hook_after_days(tmp_path: Path) -> None:
    db = Database(tmp_path / "data" / "hook_ttl.db")
    try:
        cas = ContentAddressableStore(tmp_path / "assets" / "audio_cas", db)
        k_hook_old = "a1" * 32
        k_hook_recent = "b2" * 32
        k_body_old = "c3" * 32

        cas.put_atomic(k_hook_old, b"fLaC_hook_old", {}, {}, ext="flac", pinned=True)
        cas.put_atomic(k_hook_recent, b"fLaC_hook_recent", {}, {}, ext="flac", pinned=True)
        cas.put_atomic(k_body_old, b"fLaC_body_old", {}, {}, ext="flac", pinned=False, ref_count=0)

        old_40d = (datetime.now(UTC) - timedelta(days=40)).isoformat()
        old_10d = (datetime.now(UTC) - timedelta(days=10)).isoformat()
        with db.transaction(immediate=True) as conn:
            conn.execute(
                "UPDATE media_blobs SET last_used_at = ? WHERE sha256 IN (?, ?)",
                (old_40d, k_hook_old, k_body_old),
            )
            conn.execute(
                "UPDATE media_blobs SET last_used_at = ? WHERE sha256 = ?",
                (old_10d, k_hook_recent),
            )

        # Default unpin_hook_after_days=None NEVER deletes pinned hooks
        assert cas.gc_unreferenced(max_age_days=7) == 1
        assert cas.has(k_body_old) is False
        assert cas.has(k_hook_old) is True
        assert cas.has(k_hook_recent) is True

        # With unpin_hook_after_days=30, 40d-old hook is unpinned & evicted; 10d-old stays pinned
        assert cas.gc_unreferenced(max_age_days=7, unpin_hook_after_days=30) == 1
        assert cas.has(k_hook_old) is False
        assert cas.has(k_hook_recent) is True
        recent_blob = db.get_media_blob(k_hook_recent)
        assert recent_blob is not None and int(recent_blob["pinned"]) == 1

        with pytest.raises(ValueError, match="unpin_hook_after_days"):
            cas.gc_unreferenced(max_age_days=7, unpin_hook_after_days=-1)
    finally:
        db.close_all()


def test_wave2_r2a_cas_pcm_ff_samples_flac_fallback_and_gc_bool_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")

    import persiancraft.core.cas as cas_mod
    from persiancraft.providers.aligner.adapters import _flac_duration_ms

    # Raw s16le PCM starting with -1 (0xFFFF) MUST NOT be misclassified as MP3 sync
    pcm_neg_ones = struct.pack("<12000h", *([-1] * 12000))
    assert pcm_neg_ones[:2] == b"\xff\xff"
    encoded = cas_mod.encode_audio_to_flac_bytes(pcm_neg_ones, output_format="pcm_24000")
    assert encoded is not None
    flac_bytes, flac_ext = encoded
    assert flac_ext == "flac"
    assert flac_bytes.startswith(b"fLaC")
    assert _flac_duration_ms(flac_bytes[:42]) == 500

    db = Database(tmp_path / "data" / "r2a_cas.db")
    try:
        cas = ContentAddressableStore(tmp_path / "assets" / "audio_cas", db)

        # put_atomic with ext="flac" receiving raw pcm_* when encoder returns None -> .pcm fallback
        monkeypatch.setattr(cas_mod, "encode_audio_to_flac_bytes", lambda *_a, **_kw: None)
        k_fallback = "f" * 64
        entry = cas.put_atomic(
            k_fallback,
            pcm_neg_ones,
            {"words": []},
            {"provider": "elevenlabs_rest", "output_format": "pcm_24000"},
            ext="flac",
            pinned=False,
        )
        assert entry["audio_path"].suffix == ".pcm"
        assert entry["meta"]["ext"] == "pcm"
        assert entry["audio_path"].read_bytes() == pcm_neg_ones

        # gc_unreferenced rejects bool for max_age_days and max_total_bytes
        for bad_bool in (True, False):
            with pytest.raises(ValueError, match="max_age_days"):
                cas.gc_unreferenced(max_age_days=bad_bool)
            with pytest.raises(ValueError, match="max_total_bytes"):
                cas.gc_unreferenced(max_age_days=7, max_total_bytes=bad_bool)
            with pytest.raises(ValueError, match="unpin_hook_after_days"):
                cas.gc_unreferenced(max_age_days=7, unpin_hook_after_days=bad_bool)
    finally:
        db.close_all()


def _make_ieee_float32_wav_bytes(*, sample_rate: int = 24000, duration_s: float = 0.5) -> bytes:
    """Build a valid IEEE float32 RIFF/WAVE (fmt_tag=3) payload."""
    n_samples = int(sample_rate * duration_s)
    samples = [0.4 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate) for i in range(n_samples)]
    data_bytes = struct.pack(f"<{n_samples}f", *samples)
    channels = 1
    bits_per_sample = 32
    block_align = channels * (bits_per_sample // 8)
    byte_rate = sample_rate * block_align
    fmt_body = struct.pack(
        "<HHIIHH", 3, channels, sample_rate, byte_rate, block_align, bits_per_sample
    )
    fmt_chunk = b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body
    data_chunk = b"data" + struct.pack("<I", len(data_bytes)) + data_bytes
    riff_body = b"WAVE" + fmt_chunk + data_chunk
    return b"RIFF" + struct.pack("<I", len(riff_body)) + riff_body


def _make_extensible_wav_bytes(subformat_guid: bytes, *, sample_rate: int = 24000) -> bytes:
    """Build a minimal WAVE_FORMAT_EXTENSIBLE (0xFFFE) RIFF/WAVE payload."""
    channels = 1
    bits_per_sample = 16
    block_align = 2
    byte_rate = sample_rate * block_align
    fmt_body = (
        struct.pack(
            "<HHIIHHH",
            0xFFFE,
            channels,
            sample_rate,
            byte_rate,
            block_align,
            bits_per_sample,
            22,
        )
        + struct.pack("<HI", bits_per_sample, 0x4)
        + subformat_guid
    )
    assert len(fmt_body) == 40
    data_bytes = b"\x00\x00" * 1200
    fmt_chunk = b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body
    data_chunk = b"data" + struct.pack("<I", len(data_bytes)) + data_bytes
    riff_body = b"WAVE" + fmt_chunk + data_chunk
    return b"RIFF" + struct.pack("<I", len(riff_body)) + riff_body


def test_wave2_coderabbit_r1_cas_float32_wav_preserved_and_pcm_channels(tmp_path: Path) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")

    import persiancraft.core.cas as cas_mod
    from persiancraft.providers.aligner.adapters import _flac_duration_ms

    int_wav, _ = _make_sine_wav_bytes(sample_rate=24000, duration_s=0.5)
    float32_wav = _make_ieee_float32_wav_bytes(sample_rate=24000, duration_s=0.5)
    pcm_guid = b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
    float_guid = b"\x03\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
    ext_pcm_wav = _make_extensible_wav_bytes(pcm_guid)
    ext_float_wav = _make_extensible_wav_bytes(float_guid)

    assert cas_mod._is_integer_pcm_wav(int_wav) is True
    assert cas_mod._is_integer_pcm_wav(float32_wav) is False
    assert cas_mod._is_integer_pcm_wav(ext_pcm_wav) is True
    assert cas_mod._is_integer_pcm_wav(ext_float_wav) is False
    assert cas_mod.encode_audio_to_flac_bytes(float32_wav) is None
    assert cas_mod.encode_audio_to_flac_bytes(ext_float_wav) is None

    # 0.5s stereo pcm_24000 (12000 frames * 2 channels = 24000 int16 samples = 48000 bytes)
    n_frames = 12000
    stereo_samples: list[int] = []
    for i in range(n_frames):
        left = int(12000 * math.sin(2.0 * math.pi * 440.0 * i / 24000))
        right = int(12000 * math.sin(2.0 * math.pi * 880.0 * i / 24000))
        stereo_samples.extend((left, right))
    stereo_pcm = struct.pack(f"<{len(stereo_samples)}h", *stereo_samples)
    assert len(stereo_pcm) == 48000

    enc_stereo = cas_mod.encode_audio_to_flac_bytes(
        stereo_pcm,
        output_format="pcm_24000",
        channels=2,
    )
    assert enc_stereo is not None
    stereo_flac, stereo_ext = enc_stereo
    assert stereo_ext == "flac"
    assert stereo_flac.startswith(b"fLaC")
    assert _flac_duration_ms(stereo_flac[:42]) == 500
    assert ((stereo_flac[20] >> 1) & 0x07) + 1 == 2

    # Invalid channel counts return None (fail safe)
    for bad_ch in (0, -1, 9, True):
        assert (
            cas_mod.encode_audio_to_flac_bytes(
                stereo_pcm,
                output_format="pcm_24000",
                channels=bad_ch,  # type: ignore[arg-type]
            )
            is None
        )

    db = Database(tmp_path / "data" / "cr1_cas.db")
    try:
        cas = ContentAddressableStore(tmp_path / "assets" / "audio_cas", db)

        # 1. Float32 WAV stays untouched .wav (no lossy FLAC conversion)
        k_float = "1a" * 32
        e_float = cas.put_atomic(
            k_float,
            float32_wav,
            {"words": []},
            {"provider": "local_float"},
            ext="wav",
            pinned=False,
        )
        assert e_float["audio_path"].suffix == ".wav"
        assert e_float["audio_path"].read_bytes() == float32_wav
        assert "flac_compressed" not in e_float["meta"]

        # 2. Integer s16 WAV still compresses losslessly to .flac
        k_int = "2b" * 32
        e_int = cas.put_atomic(
            k_int,
            int_wav,
            {"words": []},
            {"provider": "tiny_ava_v2"},
            ext="wav",
            pinned=False,
        )
        assert e_int["audio_path"].suffix == ".flac"
        assert e_int["audio_path"].read_bytes().startswith(b"fLaC")
        assert _flac_duration_ms(e_int["audio_path"].read_bytes()[:42]) == 500

        # 3. Stereo pcm_24000 via put_atomic preserves channels=2 and 500ms duration
        k_stereo = "3c" * 32
        e_stereo = cas.put_atomic(
            k_stereo,
            stereo_pcm,
            {"words": []},
            {"provider": "elevenlabs_rest", "output_format": "pcm_24000", "channels": 2},
            ext="pcm",
            pinned=False,
        )
        assert e_stereo["audio_path"].suffix == ".flac"
        stored_stereo = e_stereo["audio_path"].read_bytes()
        assert stored_stereo.startswith(b"fLaC")
        assert _flac_duration_ms(stored_stereo[:42]) == 500
        assert ((stored_stereo[20] >> 1) & 0x07) + 1 == 2

        # 4. Invalid meta channels skips auto-FLAC instead of corrupting audio as mono
        k_bad_ch = "4d" * 32
        e_bad_ch = cas.put_atomic(
            k_bad_ch,
            stereo_pcm,
            {"words": []},
            {"provider": "elevenlabs_rest", "output_format": "pcm_24000", "channels": 9},
            ext="pcm",
            pinned=False,
        )
        assert e_bad_ch["audio_path"].suffix == ".pcm"
        assert e_bad_ch["audio_path"].read_bytes() == stereo_pcm
    finally:
        db.close_all()


# ----------------------------------------------------------------------
# ResourceGovernor tests
# ----------------------------------------------------------------------
def test_probe_resources_and_birefnet_gate(tmp_path: Path) -> None:
    snap = probe_resources(tmp_path)
    assert snap.total_disk_gib > 0
    assert snap.free_disk_gib > 0
    assert snap.total_ram_mib >= 0

    settings_4g = _make_settings(tmp_path, runtime_profile="4gb_safe")
    settings_6g = _make_settings(tmp_path, runtime_profile="6gb_studio")
    db = Database(settings_6g.resolved_db_path())

    gov_4g = ResourceGovernor(settings_4g, db)
    gov_6g = ResourceGovernor(settings_6g, db)
    assert gov_4g.profile_limits["ffmpeg_threads"] < gov_6g.profile_limits["ffmpeg_threads"]

    low_ram = ResourceSnapshot(
        total_ram_mib=4096.0,
        free_ram_mib=2600.0,
        free_ram_gib=2.54,
        total_disk_gib=50.0,
        free_disk_gib=10.0,
        probed_path=str(tmp_path),
        captured_at=datetime.now(UTC).isoformat(),
    )
    high_ram = ResourceSnapshot(
        total_ram_mib=6144.0,
        free_ram_mib=2800.0,
        free_ram_gib=2.73,
        total_disk_gib=50.0,
        free_disk_gib=10.0,
        probed_path=str(tmp_path),
        captured_at=datetime.now(UTC).isoformat(),
    )
    assert gov_6g.can_run_birefnet(low_ram) is False
    assert gov_6g.can_run_birefnet(high_ram) is True


@pytest.mark.asyncio
async def test_governor_heavy_lock_evicts_warm_cache_serializes_and_resumes(
    tmp_path: Path,
) -> None:
    settings = _make_settings(
        tmp_path,
        min_free_disk_gib=2.0,
        min_free_ram_mib=400,
        birefnet_min_free_ram_gib=2.6,
    )
    db = Database(settings.resolved_db_path())

    healthy_snap = ResourceSnapshot(
        total_ram_mib=6144.0,
        free_ram_mib=3000.0,
        free_ram_gib=2.93,
        total_disk_gib=50.0,
        free_disk_gib=15.0,
        probed_path=str(tmp_path),
        captured_at=datetime.now(UTC).isoformat(),
    )
    gov = ResourceGovernor(settings, db, snapshot_provider=lambda _p: healthy_snap)

    evictions: list[str] = []
    gov.register_evictable_cache("tiny-ava-v2", lambda: evictions.append("tiny-ava-v2"))

    # Verify serialization via Semaphore(1) and warm-cache eviction on every lock acquire
    active_count = 0
    max_observed_concurrency = 0

    async def _worker(stage: str) -> None:
        nonlocal active_count, max_observed_concurrency
        async with gov.acquire_heavy_lock(stage):
            active_count += 1
            max_observed_concurrency = max(max_observed_concurrency, active_count)
            await asyncio.sleep(0.03)
            active_count -= 1

    await asyncio.gather(_worker("ffmpeg_render_1"), _worker("ffmpeg_render_2"))
    assert max_observed_concurrency == 1
    assert evictions == ["tiny-ava-v2", "tiny-ava-v2"]

    # Low disk triggers InsufficientResourcesError and still releases semaphore
    low_disk = ResourceSnapshot(
        total_ram_mib=6144.0,
        free_ram_mib=3000.0,
        free_ram_gib=2.93,
        total_disk_gib=50.0,
        free_disk_gib=1.2,
        probed_path=str(tmp_path),
        captured_at=datetime.now(UTC).isoformat(),
    )
    with pytest.raises(InsufficientResourcesError):
        async with gov.acquire_heavy_lock("render", snapshot_provider=lambda _p: low_disk):
            pass

    # Low RAM for BiRefNet triggers InsufficientResourcesError
    low_birefnet_ram = ResourceSnapshot(
        total_ram_mib=4096.0,
        free_ram_mib=1800.0,
        free_ram_gib=1.76,
        total_disk_gib=50.0,
        free_disk_gib=10.0,
        probed_path=str(tmp_path),
        captured_at=datetime.now(UTC).isoformat(),
    )
    with pytest.raises(InsufficientResourcesError):
        async with gov.acquire_heavy_lock(
            "birefnet_matting", snapshot_provider=lambda _p: low_birefnet_ram
        ):
            pass

    # Lock must still be acquirable after failed pre-flight gates
    async with gov.acquire_heavy_lock("post_error_render") as snap:
        assert snap.free_disk_gib == 15.0

    # Write-ahead job step persistence survives restart
    db.upsert_job_step(
        job_id="job_42",
        step_key="audio_block_0",
        stage="CAS_COMMITTED",
        idempotency_key="job_42:audio_block_0:v1",
        payload={"cache_key": "abc123", "credits": 45},
    )
    db.upsert_job_step(
        job_id="job_42",
        step_key="render_final",
        stage="RENDERED",
        idempotency_key="job_42:render_final:v1",
        payload={"output": "out.mp4"},
    )

    # Simulate process restart with a new Database instance
    db_restarted = Database(settings.resolved_db_path())
    try:
        completed = {
            str(row["step_key"]): {
                **row,
                "payload": json.loads(row["payload_json"]) if row["payload_json"] else None,
            }
            for row in db_restarted.get_job_steps("job_42")
        }
        assert set(completed.keys()) == {"audio_block_0", "render_final"}
        assert completed["audio_block_0"]["stage"] == "CAS_COMMITTED"
        assert completed["audio_block_0"]["payload"]["credits"] == 45
    finally:
        db_restarted.close_all()


def test_wave2_coderabbit_r2_cas_skips_pcm32_and_extensible_pcm32(tmp_path: Path) -> None:
    """PCM32 (fmt_tag=1 and 0xFFFE) must skip FLAC conversion to preserve full precision."""
    import persiancraft.core.cas as cas_mod

    # 1. Classic PCM32 WAV (fmt_tag=1, bits_per_sample=32) with nonzero low 8 bits
    sr = 24000
    pcm32_samples = struct.pack(
        "<8i", 0x01020305, -0x01020307, 0x000000FF, -0x00000081, 1, -1, 7, -9
    )
    fmt32 = struct.pack("<HHIIHH", 1, 1, sr, sr * 4, 4, 32)
    data_chunk = b"data" + struct.pack("<I", len(pcm32_samples)) + pcm32_samples
    riff_body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt32)) + fmt32 + data_chunk
    pcm32_wav = b"RIFF" + struct.pack("<I", len(riff_body)) + riff_body

    # 2. Extensible PCM32 WAV (fmt_tag=0xFFFE, bits_per_sample=32)
    pcm_guid = b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
    fmt_ext32 = (
        struct.pack("<HHIIHHH", 0xFFFE, 1, sr, sr * 4, 4, 32, 22)
        + struct.pack("<HI", 32, 0x4)
        + pcm_guid
    )
    ext_body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt_ext32)) + fmt_ext32 + data_chunk
    ext_pcm32_wav = b"RIFF" + struct.pack("<I", len(ext_body)) + ext_body

    assert cas_mod._is_integer_pcm_wav(pcm32_wav) is False
    assert cas_mod._is_integer_pcm_wav(ext_pcm32_wav) is False
    assert cas_mod.encode_audio_to_flac_bytes(pcm32_wav) is None
    assert cas_mod.encode_audio_to_flac_bytes(ext_pcm32_wav) is None

    db = Database(tmp_path / "data" / "cr2_pcm32.db")
    try:
        cas = ContentAddressableStore(tmp_path / "assets" / "audio_cas", db)
        entry = cas.put_atomic(
            "3c" * 32,
            pcm32_wav,
            {"words": []},
            {"provider": "local_pcm32"},
            ext="wav",
            pinned=False,
        )
        assert entry["audio_path"].suffix == ".wav"
        assert entry["audio_path"].read_bytes() == pcm32_wav
        assert "flac_compressed" not in entry["meta"]
    finally:
        db.close_all()
