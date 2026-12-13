"""v1.1 Sprint 3 Track A tests & micro-benchmarks: SQLite reuse, cgroup v2, ONNX, and hot paths."""

from __future__ import annotations

import concurrent.futures
import ctypes
import gc
import io
import json
import logging
import math
import os
import sqlite3
import struct
import threading
import time
import types
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from persiancraft.compositor.graph import _load_safe_zones_cached, load_safe_zones
from persiancraft.compositor.linter import ProjectLinter
from persiancraft.core.db import Database
from persiancraft.core.domain import BeatSpec, ProjectMeta, ProjectSpecV1, RectPx
from persiancraft.core.governor import (
    _read_cgroup_v2_memory,
    _read_proc_meminfo,
    _resolve_cgroup_v2_dirs,
    probe_resources,
)
from persiancraft.core.ledger import CreditLedger
from persiancraft.core.observability import configure_structured_logging, log_structured_event
from persiancraft.core.persian import NBSP, ZWNJ, bind_persian_orphans
from persiancraft.core.security import (
    _get_dns_executor,
    clear_runtime_secrets,
    redact_secrets,
    register_runtime_secret,
    shutdown_dns_executor,
    ssrf_safe_fetch,
)
from persiancraft.core.settings import Settings
from persiancraft.providers.voice import local_fallbacks as voice_fallbacks
from persiancraft.providers.voice.local_fallbacks import (
    Ava82mFallbackProvider,
    TinyAvaPreviewProvider,
    create_onnx_session_options,
    trim_silence_edges_binary_search,
)
from persiancraft.tools.taste_profiler import (
    _SRGB_LUT,
    _srgb_channel_to_linear,
    compute_temporal_variance_mask,
    srgb_to_cielab,
)


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        env="test",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        auth_disabled_in_tests=True,
        min_free_disk_gib=0.01,
        min_free_ram_mib=1,
    )


def _make_pcm16(sample_rate: int, segments: list[tuple[int, float]]) -> bytes:
    samples: list[int] = []
    phase = 0
    for duration_ms, amp in segments:
        count = round(sample_rate * duration_ms / 1000.0)
        for _ in range(count):
            val = amp * math.sin(2.0 * math.pi * 440.0 * phase / sample_rate)
            clamped = max(-32768, min(32767, round(val * 32767.0)))
            samples.append(clamped)
            phase += 1
    return struct.pack(f"<{len(samples)}h", *samples)


def _reference_trim_silence(
    samples: list[float] | bytes,
    sample_rate: int = 16000,
    *,
    threshold_rms: float = 0.01,
    frame_ms: int = 10,
    pad_ms: int = 20,
) -> tuple[int, int]:
    """Reference two-pass float-list implementation for mathematical parity verification."""
    if isinstance(samples, (bytes, bytearray, memoryview)):
        raw = bytes(samples)
        floats = [s / 32768.0 for s in struct.unpack(f"<{len(raw) // 2}h", raw)] if raw else []
    else:
        floats = [float(x) for x in samples]
    total_samples = len(floats)
    if total_samples == 0:
        return (0, 0)
    frame_len = max(1, round(sample_rate * frame_ms / 1000.0))
    num_frames = (total_samples + frame_len - 1) // frame_len
    active_frames: list[int] = []
    for idx in range(num_frames):
        chunk = floats[idx * frame_len : min(total_samples, (idx + 1) * frame_len)]
        rms = math.sqrt(sum(v * v for v in chunk) / len(chunk))
        if rms >= threshold_rms:
            active_frames.append(idx)
    if not active_frames:
        return (0, 0)
    pad_samples = round(sample_rate * pad_ms / 1000.0)
    start_sample = max(0, active_frames[0] * frame_len - pad_samples)
    end_sample = min(total_samples, (active_frames[-1] + 1) * frame_len + pad_samples)
    return (start_sample, end_sample)


# ----------------------------------------------------------------------
# 1. SQLite Thread-Local Reuse, PRAGMAs, Indexes, Backup, WAL & Prune
# ----------------------------------------------------------------------
def test_sqlite_thread_local_reuse_pragmas_indexes_and_close_all(tmp_path: Path) -> None:
    db = Database(tmp_path / "data" / "sprint3.db")
    try:
        # Thread-local reuse: repeated reads return the exact same sqlite3.Connection object.
        with db.read_connection() as conn1:
            id1 = id(conn1)
            assert int(conn1.execute("PRAGMA foreign_keys;").fetchone()[0]) == 1
            assert int(conn1.execute("PRAGMA busy_timeout;").fetchone()[0]) == 5000
            assert int(conn1.execute("PRAGMA journal_size_limit;").fetchone()[0]) == 67108864
            assert int(conn1.execute("PRAGMA cache_size;").fetchone()[0]) == -8000
            assert int(conn1.execute("PRAGMA mmap_size;").fetchone()[0]) == 33_554_432
            assert int(conn1.execute("PRAGMA temp_store;").fetchone()[0]) == 2  # MEMORY
            assert str(conn1.execute("PRAGMA journal_mode;").fetchone()[0]).lower() == "wal"

        with db.read_connection() as conn2:
            assert id(conn2) == id1

        # Nested transaction uses SAVEPOINT cleanly and preserves outer rollback/commit semantics.
        with db.transaction(immediate=True) as outer:
            assert id(outer) == id1
            outer.execute(
                "INSERT INTO system_flags(key, value_json, updated_at) VALUES (?, ?, ?)",
                ("outer_ok", "true", "2026-01-01T00:00:00+00:00"),
            )
            with (
                pytest.raises(RuntimeError, match="inner_boom"),
                db.transaction(immediate=True) as inner,
            ):
                assert id(inner) == id1
                inner.execute(
                    "INSERT INTO system_flags(key, value_json, updated_at) VALUES (?, ?, ?)",
                    ("inner_rolled_back", "true", "2026-01-01T00:00:00+00:00"),
                )
                raise RuntimeError("inner_boom")

        assert db.get_flag("outer_ok") is True
        assert db.get_flag("inner_rolled_back") is None

        # Multi-thread safety: each thread gets its own distinct persistent connection.
        worker_conn_ids: list[int] = []
        lock = threading.Lock()

        def _worker(worker_idx: int) -> None:
            db.set_flag(f"thread_flag_{worker_idx}", worker_idx)
            with db.read_connection() as c_a:
                first = id(c_a)
            with db.read_connection() as c_b:
                second = id(c_b)
            assert first == second
            assert db.get_flag(f"thread_flag_{worker_idx}") == worker_idx
            with lock:
                worker_conn_ids.append(first)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_worker, i) for i in range(4)]
            for fut in futs:
                fut.result()
            assert len(db._live_holders) >= 2

        gc.collect()
        assert len(worker_conn_ids) == 4
        # Once pool workers retire, only the main thread's connection remains tracked.
        assert len(db._live_holders) == 1

        # All 4 composite indexes exist in sqlite_master and match query plans.
        with db.read_connection() as conn:
            indexes = {
                str(row["name"])
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'index'"
                ).fetchall()
            }
            expected_indexes = {
                "idx_projects_status_updated",
                "idx_ad_campaigns_enabled_updated",
                "idx_overlay_templates_type_updated",
                "idx_job_steps_job_updated_step",
            }
            assert expected_indexes.issubset(indexes)

            plan_proj = " ".join(
                str(r["detail"])
                for r in conn.execute(
                    "EXPLAIN QUERY PLAN SELECT * FROM projects "
                    "WHERE status = ? ORDER BY updated_at DESC LIMIT ?",
                    ("DRAFT", 10),
                ).fetchall()
            )
            assert "idx_projects_status_updated" in plan_proj

        # CreditLedger reuses thread-local connection cleanly.
        ledger = CreditLedger(db, _make_settings(tmp_path))
        res_id = ledger.reserve("proj_1", "blk_1", "elevenlabs", "eleven_v4", 50, 50)
        assert ledger.daily_spent_or_reserved() == 50
        assert ledger.get_reservation(res_id) is not None

        # close_all() closes all tracked connections, is idempotent, and next read reopens.
        db.close_all()
        db.close_all()
        assert len(db._live_holders) == 0
        assert db.get_flag("outer_ok") is True
        assert len(db._live_holders) == 1
    finally:
        db.close_all()


def test_sqlite_retired_worker_threads_release_and_close_connections(tmp_path: Path) -> None:
    db = Database(tmp_path / "data" / "worker_churn.db")
    try:
        # Close main-thread setup connection so only short-lived worker threads are measured.
        db.close_all()
        assert len(db._live_holders) == 0

        retired_conns: list[sqlite3.Connection] = []
        conns_lock = threading.Lock()

        def _short_lived_worker(idx: int) -> None:
            db.set_flag(f"churn_flag_{idx}", idx)
            with db.read_connection() as conn:
                with conns_lock:
                    retired_conns.append(conn)
                assert db.get_flag(f"churn_flag_{idx}") == idx

        threads = [threading.Thread(target=_short_lived_worker, args=(i,)) for i in range(20)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        gc.collect()
        assert len(retired_conns) == 20
        assert len(db._live_holders) == 0
        for conn in retired_conns:
            with pytest.raises(sqlite3.ProgrammingError):
                _ = conn.in_transaction
    finally:
        db.close_all()


def test_sqlite_chunked_backup_partial_cleanup_wal_checkpoint_and_prune(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = Database(tmp_path / "data" / "maint.db")
    try:
        db.upsert_project("p_bak", "Backup Demo", "DRAFT", '{"id":"p_bak"}')

        # Successful chunked backup_to()
        target = tmp_path / "backups" / "manual_backup.db"
        out_path = db.backup_to(target, pages=100, sleep=0.01)
        assert out_path == target
        assert target.is_file()

        check_conn = sqlite3.connect(str(target))
        try:
            row = check_conn.execute("SELECT title FROM projects WHERE id = 'p_bak'").fetchone()
            assert row is not None and row[0] == "Backup Demo"
        finally:
            check_conn.close()

        # Partial backup file MUST be unlinked if src_conn.backup() raises.
        broken_target = tmp_path / "backups" / "partial_should_be_removed.db"
        real_open_backup = db._open_backup_source_conn

        class _FailingBackupConn:
            def __init__(self, inner: sqlite3.Connection) -> None:
                self._inner = inner

            def backup(self, dst: sqlite3.Connection, **kwargs: Any) -> None:
                assert kwargs.get("pages") == 250
                assert kwargs.get("sleep") == 0.01
                dst.execute("CREATE TABLE partial_marker(x INT)")
                dst.commit()
                raise sqlite3.OperationalError("simulated disk full during backup")

            def close(self) -> None:
                self._inner.close()

        monkeypatch.setattr(
            db,
            "_open_backup_source_conn",
            lambda: _FailingBackupConn(real_open_backup()),
        )
        with pytest.raises(sqlite3.OperationalError, match="simulated disk full"):
            db.backup_to(broken_target)
        assert not broken_target.exists()
        monkeypatch.setattr(db, "_open_backup_source_conn", real_open_backup)

        # wal_checkpoint default PASSIVE + allowlist validation
        busy, _log, _ckpt = db.wal_checkpoint()
        assert busy == 0
        with pytest.raises(ValueError, match="Unsupported WAL checkpoint mode"):
            db.wal_checkpoint("DROP TABLE projects")

        # prune_old_logs deletes only rows older than retention_days
        old_ts = (datetime.now(UTC) - timedelta(days=45)).isoformat()
        recent_ts = (datetime.now(UTC) - timedelta(days=2)).isoformat()
        with db.transaction(immediate=True) as conn:
            conn.execute(
                "INSERT INTO audit_log(actor, action, target, detail_json, created_at) "
                "VALUES (?, ?, ?, NULL, ?)",
                ("sys", "old_event", "t1", old_ts),
            )
            conn.execute(
                "INSERT INTO audit_log(actor, action, target, detail_json, created_at) "
                "VALUES (?, ?, ?, NULL, ?)",
                ("sys", "recent_event", "t2", recent_ts),
            )

        deleted = db.prune_old_logs(retention_days=30)
        assert deleted == 1
        remaining = db.list_audit_logs(limit=10)
        assert len(remaining) == 1
        assert remaining[0]["action"] == "recent_event"

        with pytest.raises(ValueError, match="non-negative integer"):
            db.prune_old_logs(retention_days=-1)
    finally:
        db.close_all()


def test_microbenchmark_sqlite_500_reads(tmp_path: Path) -> None:
    db = Database(tmp_path / "data" / "bench.db")
    try:
        db.upsert_project("bench_p1", "Bench Project", "DRAFT", '{"v":1}')
        # Warm thread-local connection
        assert db.get_project("bench_p1") is not None

        t0 = time.perf_counter()
        for _ in range(500):
            row = db.get_project("bench_p1")
            assert row is not None
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Sanity bound: 500 reused reads should easily complete well under 2 seconds.
        assert elapsed_ms < 2000.0
    finally:
        db.close_all()


# ----------------------------------------------------------------------
# 2. cgroup v2 Memory Ceiling & Early-Exit /proc/meminfo
# ----------------------------------------------------------------------
def test_governor_cgroup_v2_clamping_and_early_exit_meminfo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Build synthetic /proc/meminfo with 60+ trailing lines to prove early exit works.
    meminfo_lines = [
        "MemTotal:        8388608 kB",
        "MemFree:         2097152 kB",
        "MemAvailable:    4194304 kB",
        *[f"ExtraMetric{i}: 12345 kB" for i in range(60)],
    ]
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("\n".join(meminfo_lines) + "\n", encoding="utf-8")

    total_mib, avail_mib = _read_proc_meminfo(meminfo)
    assert total_mib == pytest.approx(8192.0)
    assert avail_mib == pytest.approx(4096.0)

    # Verify early exit stops iterating as soon as the 3 keys are seen.
    lines_read = 0
    real_open = Path.open

    def _counting_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        fh = real_open(self, *args, **kwargs)
        if self != meminfo:
            return fh

        class _Wrapper:
            def __enter__(self) -> _Wrapper:
                return self

            def __exit__(self, *exc: Any) -> None:
                fh.close()

            def __iter__(self) -> _Wrapper:
                return self

            def __next__(self) -> str:
                nonlocal lines_read
                line = next(fh)
                lines_read += 1
                return line

        return _Wrapper()

    monkeypatch.setattr(Path, "open", _counting_open)
    t2, a2 = _read_proc_meminfo(meminfo)
    monkeypatch.setattr(Path, "open", real_open)
    assert (t2, a2) == (total_mib, avail_mib)
    assert lines_read == 3

    # cgroup v2 numeric limit clamps host RAM cleanly
    cg_max = tmp_path / "memory.max"
    cg_cur = tmp_path / "memory.current"
    cg_max.write_text(str(2048 * 1024 * 1024), encoding="utf-8")  # 2048 MiB
    cg_cur.write_text(str(1536 * 1024 * 1024), encoding="utf-8")  # 1536 MiB used -> 512 MiB avail

    cg_vals = _read_cgroup_v2_memory(cg_max, cg_cur)
    assert cg_vals is not None
    assert cg_vals[0] == pytest.approx(2048.0)
    assert cg_vals[1] == pytest.approx(512.0)

    snap_clamped = probe_resources(
        tmp_path,
        meminfo_path=meminfo,
        cgroup_max_path=cg_max,
        cgroup_current_path=cg_cur,
    )
    assert snap_clamped.total_ram_mib == pytest.approx(2048.0)
    assert snap_clamped.free_ram_mib == pytest.approx(512.0)
    assert snap_clamped.free_ram_gib == pytest.approx(0.5)

    # memory.max == "max" is ignored (returns host values)
    cg_max.write_text("max\n", encoding="utf-8")
    assert _read_cgroup_v2_memory(cg_max, cg_cur) is None
    snap_unlimited = probe_resources(
        tmp_path,
        meminfo_path=meminfo,
        cgroup_max_path=cg_max,
        cgroup_current_path=cg_cur,
    )
    assert snap_unlimited.total_ram_mib == pytest.approx(8192.0)
    assert snap_unlimited.free_ram_mib == pytest.approx(4096.0)

    # Missing cgroup files are ignored cleanly
    assert _read_cgroup_v2_memory(tmp_path / "missing.max", tmp_path / "missing.cur") is None


def test_governor_cgroup_v2_proc_hierarchy_and_ancestor_limits(tmp_path: Path) -> None:
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:        8388608 kB\nMemFree:         2097152 kB\nMemAvailable:    4194304 kB\n",
        encoding="utf-8",
    )

    cg_root = tmp_path / "cgroup"
    slice_dir = cg_root / "system.slice"
    service_dir = slice_dir / "persiancraft-api.service"
    service_dir.mkdir(parents=True)

    proc_cgroup = tmp_path / "proc_self_cgroup"
    proc_cgroup.write_text("0::/system.slice/persiancraft-api.service\n", encoding="utf-8")

    resolved = _resolve_cgroup_v2_dirs(proc_cgroup, cg_root)
    assert resolved == [service_dir, slice_dir, cg_root]

    # (a) Service unit sets MemoryMax=1.6G while cgroup root has no memory.max file.
    limit_1_6g = int(1.6 * 1024 * 1024 * 1024)
    current_600m = 600 * 1024 * 1024
    (service_dir / "memory.max").write_text(f"{limit_1_6g}\n", encoding="utf-8")
    (service_dir / "memory.current").write_text(f"{current_600m}\n", encoding="utf-8")

    snap_unit = probe_resources(
        tmp_path,
        meminfo_path=meminfo,
        proc_cgroup_path=proc_cgroup,
        cgroup_root=cg_root,
    )
    assert snap_unit.total_ram_mib == pytest.approx(limit_1_6g / (1024 * 1024), abs=0.02)
    assert snap_unit.free_ram_mib == pytest.approx(
        (limit_1_6g - current_600m) / (1024 * 1024),
        abs=0.02,
    )

    # (b) Tighter ancestor slice limit caps child unit's total and available RAM.
    slice_limit_1g = 1024 * 1024 * 1024
    slice_current_800m = 800 * 1024 * 1024
    (slice_dir / "memory.max").write_text(f"{slice_limit_1g}\n", encoding="utf-8")
    (slice_dir / "memory.current").write_text(f"{slice_current_800m}\n", encoding="utf-8")

    snap_ancestor = probe_resources(
        tmp_path,
        meminfo_path=meminfo,
        proc_cgroup_path=proc_cgroup,
        cgroup_root=cg_root,
    )
    assert snap_ancestor.total_ram_mib == pytest.approx(1024.0)
    assert snap_ancestor.free_ram_mib == pytest.approx(224.0)

    # (c) "max" everywhere falls back to host /proc/meminfo RAM values.
    (service_dir / "memory.max").write_text("max\n", encoding="utf-8")
    (slice_dir / "memory.max").write_text("max\n", encoding="utf-8")
    (cg_root / "memory.max").write_text("max\n", encoding="utf-8")
    (cg_root / "memory.current").write_text("0\n", encoding="utf-8")

    assert _read_cgroup_v2_memory(proc_cgroup_path=proc_cgroup, cgroup_root=cg_root) is None
    snap_host = probe_resources(
        tmp_path,
        meminfo_path=meminfo,
        proc_cgroup_path=proc_cgroup,
        cgroup_root=cg_root,
    )
    assert snap_host.total_ram_mib == pytest.approx(8192.0)
    assert snap_host.free_ram_mib == pytest.approx(4096.0)

    # Path traversal entries in /proc/self/cgroup must never escape cgroup_root.
    proc_escape = tmp_path / "proc_escape_cgroup"
    proc_escape.write_text("0::/../../etc\n", encoding="utf-8")
    assert _resolve_cgroup_v2_dirs(proc_escape, cg_root) == [cg_root]


# ----------------------------------------------------------------------
# 3. ONNX enable_mem_pattern=False, Fast PCM16 Silence Trim & evict()
# ----------------------------------------------------------------------
def test_onnx_mem_pattern_pcm_trim_parity_and_evict_trim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeSessionOptions:
        def __init__(self) -> None:
            self.enable_cpu_mem_arena = True
            self.enable_mem_pattern = True
            self.intra_op_num_threads = 4
            self.inter_op_num_threads = 4

    fake_ort = types.SimpleNamespace(SessionOptions=_FakeSessionOptions)
    opts = create_onnx_session_options(ort_module=fake_ort)
    assert opts.enable_cpu_mem_arena is False
    assert opts.enable_mem_pattern is False
    assert opts.intra_op_num_threads == 1
    assert opts.inter_op_num_threads == 1

    # PCM16 fast-path parity across bytes, bytearray, memoryview, and float sequences
    sr = 16000
    pcm_bytes = _make_pcm16(
        sr,
        [
            (300, 0.0),
            (150, 0.35),
            (250, 0.0),
            (120, 0.5),
            (400, 0.0),
        ],
    )
    expected = _reference_trim_silence(pcm_bytes, sample_rate=sr, threshold_rms=0.01)

    # Ensure PCM16 path does NOT call _decode_pcm16_or_floats
    def _fail_decode(*_a: Any, **_kw: Any) -> list[float]:
        raise AssertionError("PCM16 fast path must not allocate a full float list")

    monkeypatch.setattr(voice_fallbacks, "_decode_pcm16_or_floats", _fail_decode)

    assert trim_silence_edges_binary_search(pcm_bytes, sample_rate=sr) == expected
    assert trim_silence_edges_binary_search(bytearray(pcm_bytes), sample_rate=sr) == expected
    assert trim_silence_edges_binary_search(memoryview(pcm_bytes), sample_rate=sr) == expected

    # Float sequence parity
    floats = [s / 32768.0 for s in struct.unpack(f"<{len(pcm_bytes) // 2}h", pcm_bytes)]
    assert trim_silence_edges_binary_search(floats, sample_rate=sr) == expected

    # Silence-only, empty, threshold=0, odd-byte error
    silent_pcm = b"\x00\x00" * 1600
    assert trim_silence_edges_binary_search(silent_pcm, sample_rate=sr) == (0, 0)
    assert trim_silence_edges_binary_search(b"", sample_rate=sr) == (0, 0)
    assert trim_silence_edges_binary_search(silent_pcm, sample_rate=sr, threshold_rms=0.0) == (
        0,
        1600,
    )
    with pytest.raises(ValueError, match="even number of bytes"):
        trim_silence_edges_binary_search(b"\x00\x01\x02", sample_rate=sr)

    # evict() calls trim safely even if libc.so.6 is unavailable
    tiny = TinyAvaPreviewProvider()
    tiny.load()
    res_ok = tiny.evict()
    assert res_ok["evicted"] is True and res_ok["was_loaded"] is True

    ava = Ava82mFallbackProvider()
    ava._loaded = True
    monkeypatch.setattr(ctypes, "CDLL", lambda _name: (_ for _ in ()).throw(OSError("no libc")))
    res_fallback = ava.evict()
    assert res_fallback["evicted"] is True and res_fallback["was_loaded"] is True


def test_pcm16_trim_exact_rms_boundary_and_nd_contiguous_memoryview() -> None:
    # Exact inclusive RMS boundary: [1, 2, 3] has sum_sq=14 over 3 samples -> sqrt(14/3)/32768.
    exact_threshold = math.sqrt(14 / 3) / 32768
    pcm_boundary = struct.pack("<3h", 1, 2, 3)
    assert trim_silence_edges_binary_search(
        pcm_boundary,
        sample_rate=300,
        frame_ms=10,
        pad_ms=0,
        threshold_rms=exact_threshold,
    ) == (0, 3)
    assert trim_silence_edges_binary_search(
        [1 / 32768.0, 2 / 32768.0, 3 / 32768.0],
        sample_rate=300,
        frame_ms=10,
        pad_ms=0,
        threshold_rms=exact_threshold,
    ) == (0, 3)

    # Multidimensional C-contiguous byte memoryview (ndim == 2, format == "B") must flatten cleanly.
    raw_6 = struct.pack("<6h", *([1000] * 6))
    nd_byte_view = memoryview(raw_6).cast("B", shape=(2, 6))
    assert nd_byte_view.ndim == 2 and nd_byte_view.format == "B" and nd_byte_view.c_contiguous
    assert trim_silence_edges_binary_search(
        nd_byte_view,
        sample_rate=600,
        frame_ms=10,
        pad_ms=0,
    ) == (0, 6)

    # 2D typed int16 C-contiguous memoryview also flattens cleanly.
    nd_int16_view = memoryview(raw_6).cast("h", shape=(2, 3))
    assert trim_silence_edges_binary_search(
        nd_int16_view,
        sample_rate=600,
        frame_ms=10,
        pad_ms=0,
    ) == (0, 6)


# ----------------------------------------------------------------------
# 4. Taste Profiler: _SRGB_LUT & Single-Pass Temporal Variance
# ----------------------------------------------------------------------
def test_taste_profiler_srgb_lut_and_single_pass_variance_parity() -> None:
    assert len(_SRGB_LUT) == 256
    for ch in range(256):
        c = ch / 255.0
        ref = c / 12.92 if c <= 0.04045 else float(((c + 0.055) / 1.055) ** 2.4)
        assert abs(_srgb_channel_to_linear(ch) - ref) <= 1e-12
        assert abs(_SRGB_LUT[ch] - ref) <= 1e-12

    # Spot-check full CIELAB conversion
    l_star, a_star, b_star = srgb_to_cielab(255, 255, 255)
    assert l_star == pytest.approx(100.0, abs=1e-3)
    assert abs(a_star) < 1e-2 and abs(b_star) < 1e-2

    # Single-pass Welford temporal variance vs exact two-pass reference (including large offset)
    grids = [
        [[10000.0, 10000.2, 0.1], [0.5, 0.2, 0.9], [0.1, 0.1, 0.1]],
        [[10000.4, 10000.8, 0.9], [0.5, 0.4, 0.3], [0.1, 0.1, 0.1]],
        [[10000.2, 10000.5, 0.4], [0.5, 0.6, 0.6], [0.1, 0.1, 0.1]],
        [[10000.6, 10000.1, 0.7], [0.5, 0.8, 0.2], [0.1, 0.1, 0.1]],
    ]
    res = compute_temporal_variance_mask(grids)
    assert res["frame_count"] == 4
    assert res["grid_shape"] == [3, 3]
    assert res["recommended_caption_band"] == "bottom"

    for r in range(3):
        for c in range(3):
            series = [f[r][c] for f in grids]
            mean_v = sum(series) / len(series)
            ref_var = round(sum((v - mean_v) ** 2 for v in series) / len(series), 6)
            assert abs(res["variance_grid"][r][c] - ref_var) <= 1e-9


# ----------------------------------------------------------------------
# 5. Observability Propagation, Cached Secrets Tuple & 4-Thread DNS Pool
# ----------------------------------------------------------------------
@pytest.mark.asyncio
async def test_observability_propagate_cached_secrets_and_dns_executor() -> None:
    # Structured logger does NOT propagate to root logger
    buf = io.StringIO()
    root_records: list[logging.LogRecord] = []

    class _RootSpy(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            root_records.append(record)

    spy = _RootSpy()
    root_logger = logging.getLogger()
    pkg_logger = logging.getLogger("persiancraft")
    prev_propagate = pkg_logger.propagate
    root_logger.addHandler(spy)
    logger = configure_structured_logging(level=logging.INFO, stream=buf)
    try:
        assert logger.propagate is False
        log_structured_event(logger, logging.INFO, "sprint3_no_dup_probe")
        assert len(root_records) == 0
        lines = [line for line in buf.getvalue().splitlines() if line.strip()]
        assert len(lines) == 1
        assert json.loads(lines[0])["event"] == "sprint3_no_dup_probe"
    finally:
        root_logger.removeHandler(spy)
        for h in list(logger.handlers):
            if getattr(h, "_persiancraft_structured", False):
                logger.removeHandler(h)
        logger.propagate = prev_propagate

    # Cached length-sorted runtime secrets tuple
    from persiancraft.core import security as sec_mod

    clear_runtime_secrets()
    try:
        assert sec_mod._RUNTIME_SECRETS_SORTED == ()
        register_runtime_secret("short_sec")
        register_runtime_secret("short_sec_much_longer_token")
        assert sec_mod._RUNTIME_SECRETS_SORTED == (
            "short_sec_much_longer_token",
            "short_sec",
        )
        cached_tuple_ref = sec_mod._RUNTIME_SECRETS_SORTED
        redacted = redact_secrets("leak=short_sec_much_longer_token and short_sec")
        assert redacted == "leak=[REDACTED] and [REDACTED]"
        assert sec_mod._RUNTIME_SECRETS_SORTED is cached_tuple_ref
    finally:
        clear_runtime_secrets()
    assert sec_mod._RUNTIME_SECRETS_SORTED == ()

    # Dedicated 4-thread DNS executor ("pc-dns") used by ssrf_safe_fetch + clean shutdown
    shutdown_dns_executor(wait=True)
    observed_threads: list[str] = []

    def _spy_resolver(_host: str) -> list[str]:
        observed_threads.append(threading.current_thread().name)
        return ["93.184.216.34"]

    transport = httpx.MockTransport(lambda _req: httpx.Response(200, content=b"ok"))
    try:
        resp = await ssrf_safe_fetch(
            "https://example.com/ping",
            resolver=_spy_resolver,
            transport=transport,
        )
        assert resp["status_code"] == 200
        assert len(observed_threads) == 1
        assert observed_threads[0].startswith("pc-dns")
        executor = _get_dns_executor()
        assert executor._max_workers == 8
    finally:
        shutdown_dns_executor(wait=True)
    assert sec_mod._DNS_EXECUTOR is None


# ----------------------------------------------------------------------
# 6. Hot-Path Micro-Wins: Safe-Zone Cache, Linter G2P Reuse, Persian Bind
# ----------------------------------------------------------------------
def test_safe_zone_lru_cache_linter_g2p_reuse_and_persian_orphan_parity(
    tmp_path: Path,
) -> None:
    # Safe-zone LRU cache hit, mutation isolation, and mtime/size auto-invalidation
    _load_safe_zones_cached.cache_clear()
    cfg_file = tmp_path / "safe_zones.json"
    cfg_file.write_text(
        json.dumps({"universal": {"x": 70, "y": 260, "width": 820, "height": 1100}}),
        encoding="utf-8",
    )

    first = load_safe_zones(cfg_file)
    assert first["universal"] == RectPx(x=70, y=260, width=820, height=1100)
    info1 = _load_safe_zones_cached.cache_info()
    assert info1.misses == 1 and info1.hits == 0

    # Mutate returned dict and RectPx -> cache must NOT be poisoned
    first["universal"].x = 999
    first["injected"] = RectPx(x=1, y=1, width=10, height=10)

    second = load_safe_zones(cfg_file)
    info2 = _load_safe_zones_cached.cache_info()
    assert info2.hits == 1
    assert second["universal"].x == 70
    assert "injected" not in second

    # Update file contents + bump mtime -> cache invalidates automatically
    cfg_file.write_text(
        json.dumps({"universal": {"x": 84, "y": 280, "width": 800, "height": 1080}}),
        encoding="utf-8",
    )
    st = cfg_file.stat()
    os.utime(cfg_file, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    third = load_safe_zones(cfg_file)
    info3 = _load_safe_zones_cached.cache_info()
    assert info3.misses == 2
    assert third["universal"] == RectPx(x=84, y=280, width=800, height=1080)

    # ProjectLinter reuses a single PersianG2pTinyAdapter across beats and lint() calls
    linter = ProjectLinter({"strict_homograph_check": True})
    assert linter._g2p_adapter is None
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="g2p_reuse_proj", title="تست", lang="fa"),
        beats=[
            BeatSpec(
                id="b1",
                index=0,
                is_hook=True,
                display_text="شیر تازه آماده است",
                tts_text="شیر تازه آماده است",
                target_duration_ms=2500,
            ),
            BeatSpec(
                id="b2",
                index=1,
                display_text="دور اول تمام شد",
                tts_text="دور اول تمام شد",
                target_duration_ms=2500,
            ),
        ],
    )
    linter.lint(spec)
    adapter_first = linter._g2p_adapter
    assert adapter_first is not None
    linter.lint(spec)
    assert linter._g2p_adapter is adapter_first

    # bind_persian_orphans parity across particles, Ezafe, numbers, compound verbs, multiline
    sample = f"در این کتاب را ۵۰ دلار می{ZWNJ}تواند خرید کرد.\nخانهٔ بزرگ در تهران است"
    bound = bind_persian_orphans(sample)
    assert f"در{NBSP}این" in bound
    assert f"کتاب{NBSP}را" in bound
    assert f"۵۰{NBSP}دلار" in bound
    assert f"خرید{NBSP}کرد." in bound
    assert f"خانهٔ{NBSP}بزرگ" in bound
    assert f"در{NBSP}تهران" in bound
    assert f"کرد.{NBSP}" not in bound


# ----------------------------------------------------------------------
# 7. Wave 2: Profile-Aware SQLite Pragmas, Chunked Prune & Ephemeral Backup
# ----------------------------------------------------------------------
def test_wave2_sqlite_profile_cache_and_mmap_sizes(tmp_path: Path) -> None:
    db_4g = Database(tmp_path / "p4g.db", runtime_profile="4gb_safe")
    db_6g = Database(tmp_path / "p6g.db", runtime_profile="6gb_studio")
    db_default = Database(tmp_path / "pdef.db")
    try:
        with db_4g.read_connection() as conn4:
            assert int(conn4.execute("PRAGMA cache_size;").fetchone()[0]) == -4000
            assert int(conn4.execute("PRAGMA mmap_size;").fetchone()[0]) == 16_777_216
        with db_6g.read_connection() as conn6:
            assert int(conn6.execute("PRAGMA cache_size;").fetchone()[0]) == -8000
            assert int(conn6.execute("PRAGMA mmap_size;").fetchone()[0]) == 33_554_432
        with db_default.read_connection() as connd:
            assert int(connd.execute("PRAGMA cache_size;").fetchone()[0]) == -8000
            assert int(connd.execute("PRAGMA mmap_size;").fetchone()[0]) == 33_554_432
    finally:
        db_4g.close_all()
        db_6g.close_all()
        db_default.close_all()


def test_wave2_prune_old_logs_chunked_batches_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = Database(tmp_path / "chunked_prune.db")
    try:
        old_ts = (datetime.now(UTC) - timedelta(days=45)).isoformat()
        recent_ts = (datetime.now(UTC) - timedelta(days=2)).isoformat()
        with db.transaction(immediate=True) as conn:
            for i in range(12):
                conn.execute(
                    "INSERT INTO audit_log(actor, action, target, detail_json, created_at) "
                    "VALUES (?, ?, ?, NULL, ?)",
                    ("sys", f"old_{i}", f"t_{i}", old_ts),
                )
            for i in range(3):
                conn.execute(
                    "INSERT INTO audit_log(actor, action, target, detail_json, created_at) "
                    "VALUES (?, ?, ?, NULL, ?)",
                    ("sys", f"recent_{i}", f"r_{i}", recent_ts),
                )

        # Track number of separate immediate transactions invoked during chunked pruning
        tx_count = 0
        orig_tx = db.transaction

        def _counting_tx(*, immediate: bool = False) -> Any:
            nonlocal tx_count
            if immediate:
                tx_count += 1
            return orig_tx(immediate=immediate)

        monkeypatch.setattr(db, "transaction", _counting_tx)

        # 12 old rows with batch_size=5 -> 3 chunks (5, 5, 2)
        deleted = db.prune_old_logs(retention_days=30, batch_size=5)
        assert deleted == 12
        assert tx_count == 3

        remaining = db.list_audit_logs(limit=20)
        assert len(remaining) == 3
        assert all(str(r["action"]).startswith("recent_") for r in remaining)

        # Exact multiple boundary: 4 rows with batch_size=2 -> 3 chunks (2, 2, 0)
        with orig_tx(immediate=True) as conn:
            for i in range(4):
                conn.execute(
                    "INSERT INTO audit_log(actor, action, target, detail_json, created_at) "
                    "VALUES (?, ?, ?, NULL, ?)",
                    ("sys", f"old_exact_{i}", f"e_{i}", old_ts),
                )
        tx_count = 0
        assert db.prune_old_logs(retention_days=30, batch_size=2) == 4
        assert tx_count == 3

        for bad_batch in (0, -5, True, False):
            with pytest.raises(ValueError, match="batch_size"):
                db.prune_old_logs(retention_days=30, batch_size=bad_batch)  # type: ignore[arg-type]
    finally:
        db.close_all()


def test_wave2_ephemeral_backup_to_avoids_connect_and_uses_minimal_pragmas(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = Database(tmp_path / "ephemeral_bak.db", runtime_profile="6gb_studio")
    try:
        db.upsert_project("p_eph", "Ephemeral Backup", "DRAFT", '{"id":"p_eph"}')

        # backup_to must NOT call self.connect()
        def _forbid_connect() -> sqlite3.Connection:
            raise AssertionError("backup_to must use an ephemeral source connection, not connect()")

        monkeypatch.setattr(db, "connect", _forbid_connect)

        # Spy on ephemeral source connection pragmas & default backup kwargs
        observed: dict[str, Any] = {}
        orig_sqlite_connect = sqlite3.connect

        def _spy_connect(database: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
            conn = orig_sqlite_connect(database, *args, **kwargs)
            if str(database) == str(db.db_path):
                observed["src_conn"] = conn
            return conn

        monkeypatch.setattr(sqlite3, "connect", _spy_connect)
        target = tmp_path / "backups" / "ephemeral_out.db"
        out = db.backup_to(target)
        assert out == target
        assert target.is_file()
        assert "src_conn" in observed

        # Verify ephemeral source connection was closed after backup
        with pytest.raises(sqlite3.ProgrammingError):
            _ = observed["src_conn"].in_transaction

        # Inspect pragmas via _open_backup_source_conn directly
        eph_conn = db._open_backup_source_conn()
        try:
            assert int(eph_conn.execute("PRAGMA busy_timeout;").fetchone()[0]) == 5000
            assert int(eph_conn.execute("PRAGMA cache_size;").fetchone()[0]) == -1000
            assert int(eph_conn.execute("PRAGMA mmap_size;").fetchone()[0]) == 0
        finally:
            eph_conn.close()

        # Verify copied DB contents
        verify_conn = orig_sqlite_connect(str(target))
        try:
            row = verify_conn.execute("SELECT title FROM projects WHERE id = 'p_eph'").fetchone()
            assert row is not None and row[0] == "Ephemeral Backup"
        finally:
            verify_conn.close()

        # Dead methods removed in Wave 2
        for dead in (
            "_get_thread_conn",
            "delete_media_blob",
            "add_analytics_snapshot",
            "list_analytics_snapshots",
        ):
            assert not hasattr(db, dead)
    finally:
        db.close_all()


def test_wave2_r2a_db_connect_read_only_and_backup_base_exception_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. connect(read_only=True) on a missing DB raises OperationalError and NEVER creates the file
    missing_path = tmp_path / "missing_dir" / "does_not_exist.db"
    missing_db = Database.__new__(Database)
    missing_db.db_path = missing_path
    with pytest.raises(sqlite3.OperationalError):
        missing_db.connect(read_only=True)
    assert not missing_path.exists()

    # 2. connect(read_only=True) on an existing DB enforces query_only, minimal pragmas,
    #    allows reads, rejects writes, and NEVER registers in _live_holders
    db = Database(tmp_path / "ro_test.db")
    try:
        db.set_flag("ro_probe", {"ok": True})
        db.close_all()
        assert len(db._live_holders) == 0

        ro_conn = db.connect(read_only=True)
        try:
            assert len(db._live_holders) == 0
            assert int(ro_conn.execute("PRAGMA query_only;").fetchone()[0]) == 1
            assert int(ro_conn.execute("PRAGMA busy_timeout;").fetchone()[0]) == 5000
            assert int(ro_conn.execute("PRAGMA cache_size;").fetchone()[0]) == -1000
            assert int(ro_conn.execute("PRAGMA mmap_size;").fetchone()[0]) == 0
            row = ro_conn.execute(
                "SELECT value_json FROM system_flags WHERE key = ?", ("ro_probe",)
            ).fetchone()
            assert row is not None and json.loads(row["value_json"]) == {"ok": True}

            with pytest.raises(sqlite3.OperationalError):
                ro_conn.execute(
                    "INSERT INTO system_flags(key, value_json, updated_at) "
                    "VALUES ('ro_write', '1', '2026-01-01T00:00:00+00:00')"
                )
        finally:
            ro_conn.close()

        # 3. backup_to() closes dst_conn and unlinks partial target even on BaseException
        partial_target = tmp_path / "backups" / "cancelled_partial.db"
        real_open_backup = db._open_backup_source_conn
        observed_dst: list[sqlite3.Connection] = []

        class _BaseExcBackupConn:
            def __init__(self, inner: sqlite3.Connection) -> None:
                self._inner = inner

            def backup(self, dst: sqlite3.Connection, **_kwargs: Any) -> None:
                observed_dst.append(dst)
                dst.execute("CREATE TABLE partial_base_exc(x INT)")
                dst.commit()
                raise KeyboardInterrupt("simulated interrupt during backup")

            def close(self) -> None:
                self._inner.close()

        monkeypatch.setattr(
            db,
            "_open_backup_source_conn",
            lambda: _BaseExcBackupConn(real_open_backup()),
        )
        with pytest.raises(KeyboardInterrupt, match="simulated interrupt"):
            db.backup_to(partial_target)
        assert not partial_target.exists()
        assert len(observed_dst) == 1
        with pytest.raises(sqlite3.ProgrammingError):
            _ = observed_dst[0].in_transaction
    finally:
        db.close_all()
