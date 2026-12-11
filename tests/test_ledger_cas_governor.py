"""Tests for Database, CreditLedger, CAS, and ResourceGovernor."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import time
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
    assert db.get_schema_version() == 1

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

    snap = db.add_analytics_snapshot("p1", "youtube_shorts", viewed_vs_swiped_pct=78.5)
    assert snap["platform"] == "youtube_shorts"
    assert len(db.list_analytics_snapshots("p1")) == 1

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
    gov.record_job_step(
        job_id="job_42",
        step_key="audio_block_0",
        stage="CAS_COMMITTED",
        idempotency_key="job_42:audio_block_0:v1",
        payload={"cache_key": "abc123", "credits": 45},
    )
    gov.record_job_step(
        job_id="job_42",
        step_key="render_final",
        stage="RENDERED",
        idempotency_key="job_42:render_final:v1",
        payload={"output": "out.mp4"},
    )

    # Simulate process restart with new Database + ResourceGovernor instances
    gov_restarted = ResourceGovernor(settings, Database(settings.resolved_db_path()))
    completed = gov_restarted.get_completed_steps("job_42")
    assert set(completed.keys()) == {"audio_block_0", "render_final"}
    assert completed["audio_block_0"]["stage"] == "CAS_COMMITTED"
    assert completed["audio_block_0"]["payload"]["credits"] == 45
