"""Goal 1 TDD verification: security/SSRF, WAI ledger, Video CAS, resilience, adapters & API."""

from __future__ import annotations

import asyncio
import base64
import errno
import gzip
import json
import logging
import os
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from urllib.parse import quote, quote_plus

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from persiancraft.api.app import _run_maintenance_tick, create_app
from persiancraft.core.container import build_container
from persiancraft.core.db import SCHEMA_VERSION, Database
from persiancraft.core.domain import PluginKind
from persiancraft.core.ledger import (
    CANONICAL_USD_PER_CREDIT,
    JENCA_VND_FX_BUFFER,
    CreditGovernorError,
    CreditLedger,
    KillSwitchActiveError,
    QuotaCapExceededError,
    usd_to_canonical_credits,
)
from persiancraft.core.plugins import MediaProvider, PluginRegistry
from persiancraft.core.security import (
    SecretRedactingFilter,
    SecurityViolationError,
    clear_runtime_secrets,
    detect_media_container,
    redact_secrets,
    redact_value,
    register_runtime_secret,
    sanitize_exception_message,
    validate_external_url,
)
from persiancraft.core.settings import Settings, _read_systemd_credential
from persiancraft.providers.video_gen.base import VideoGenProvider
from persiancraft.providers.video_gen.cas import (
    VideoContentAddressableStore,
    compute_video_cas_key,
)
from persiancraft.providers.video_gen.config import load_video_providers_catalog
from persiancraft.providers.video_gen.guard import (
    VideoDownloadError,
    download_video_ssrf_safe,
    download_video_with_expiry_retry,
)
from persiancraft.providers.video_gen.models import (
    ConditioningInput,
    VideoGenRequest,
    is_pricing_stale,
)
from persiancraft.providers.video_gen.providers.blender_local import BlenderLocalVideoProvider
from persiancraft.providers.video_gen.providers.jenca import (
    JENCA_MAX_IMAGE_UPLOAD_BYTES,
    JencaVideoProvider,
    validate_jenca_conditioning,
)
from persiancraft.providers.video_gen.registry import load_video_gen_plugins
from persiancraft.providers.video_gen.resilience import (
    AsyncTokenBucket,
    SlidingWindowCircuitBreaker,
    SlidingWindowRateLimiter,
    VideoGenBulkheads,
    decorrelated_jitter_sleep,
    interruptible_sleep,
)


def _valid_mp4_bytes() -> bytes:
    # 24-byte ftyp box: size=24, type=ftyp, major=isom, minor=0, compat=iso2, mp41
    return (24).to_bytes(4, "big") + b"ftypisom\x00\x00\x02\x00iso2mp41" + b"\x00" * 32


def _valid_ebml_bytes(doc_type: bytes) -> bytes:
    # Element 0x4282 (DocType) + VINT size + payload
    dt_elem = b"\x42\x82" + bytes([0x80 | len(doc_type)]) + doc_type
    # EBML header magic + VINT size + dt_elem
    return b"\x1a\x45\xdf\xa3" + bytes([0x80 | len(dt_elem)]) + dt_elem + b"\x00" * 16


def _isolated_settings(tmp_path: Path, **overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "env": "test",
        "auth_disabled_in_tests": True,
        "data_dir": tmp_path / "data",
        "assets_dir": tmp_path / "assets",
        "backups_dir": tmp_path / "backups",
        "synthesis_kill_switch": False,
        "video_budget_enabled": True,
        "video_max_credits_per_job": 25000,
        "video_daily_credit_cap": 100000,
    }
    base.update(overrides)
    return Settings(**base)


# ---------------------------------------------------------------------------
# 1. Security, Redaction, SSRF, Credentials & Container Sniffing
# ---------------------------------------------------------------------------
def test_secret_redaction_patterns_runtime_variants_and_exception_cycles() -> None:
    clear_runtime_secrets()
    try:
        raw_secret = "fal_key_id_123456:SuperSecretValue+99/AB=="
        register_runtime_secret(raw_secret)

        # Raw, quote, quote_plus, lowercase %xx, base64 padded/unpadded, colon-split part
        b64 = base64.b64encode(raw_secret.encode()).decode()
        samples = [
            raw_secret,
            quote(raw_secret, safe=""),
            quote_plus(raw_secret),
            quote(raw_secret, safe="").lower(),
            b64,
            b64.rstrip("="),
            "SuperSecretValue+99/AB==",
            "fal_key_id_123456",
        ]
        for s in samples:
            assert "[REDACTED]" in redact_secrets(f"leaked={s}")
            assert s not in redact_secrets(f"leaked={s}")

        # Auth schemes, provider headers, standalone Key/ApiKey, userinfo, query params
        k_tok = "myid_0000:" + "mysecret_0000"
        text = (
            f"Authorization: Key {k_tok} "
            "Authorization: Digest tok12345678 "
            "x-fal-key: secretfal123 "
            "x-runpod-api-key=rp_secret_99 "
            "x-higgsfield-key: hf_sec_88 "
            "api-key: generic_sec_77 "
            "ApiKey standalone_secret_9999 "
            "https://alice:hunter2@cdn.example.com/v.mp4?"
            "x-amz-security-token=AAA&x-goog-signature=BBB&fal_key=CCC&jwt=DDD&sas=EEE"
        )
        red = redact_secrets(text)
        for leaked in (
            k_tok,
            "tok12345678",
            "secretfal123",
            "rp_secret_99",
            "hf_sec_88",
            "generic_sec_77",
            "standalone_secret_9999",
            "alice:hunter2",
            "AAA",
            "BBB",
            "CCC",
            "DDD",
            "EEE",
        ):
            assert leaked not in red, f"Leaked token {leaked!r} in {red!r}"

        # redact_value preserves primitives and scrubs SecretStr, bytes, URL, Headers, Path
        val = redact_value(
            {
                "n": None,
                "flag": True,
                "count": 42,
                "ratio": 1.5,
                "api_key": SecretStr("top-secret-val"),
                "token": b"bytes-secret",
                "x-fal-key": ["list-secret"],
                "empty_token": "",
                "raw_bytes": b"Bearer my_bearer_tok_123",
                "url": httpx.URL("https://user:pw@api.example.com/x?access_token=tok999"),
                "headers": httpx.Headers({"Authorization": "Key abcdef12:ghijkl34"}),
                "path": Path(f"uploads/{raw_secret}.mp4"),
            }
        )
        assert val["n"] is None
        assert val["flag"] is True
        assert val["count"] == 42
        assert val["ratio"] == 1.5
        assert val["api_key"] == "[REDACTED]"
        assert val["token"] == "[REDACTED]"
        assert val["x-fal-key"] == "[REDACTED]"
        assert val["empty_token"] == ""
        assert "my_bearer_tok_123" not in val["raw_bytes"]
        assert "pw" not in val["url"] and "tok999" not in val["url"]
        assert "ghijkl34" not in val["headers"]
        assert raw_secret not in val["path"]

        # Cycle-safe sanitize_exception_message
        e1 = ValueError("outer Authorization: Bearer secret_outer_111")
        e2 = RuntimeError("inner x-runpod-api-key=secret_inner_222")
        e1.__cause__ = e2
        e2.__context__ = e1  # deliberate cycle
        sanitized = sanitize_exception_message(e1)
        assert "secret_outer_111" not in sanitized
        assert "secret_inner_222" not in sanitized
        assert "ValueError" in sanitized and "RuntimeError" in sanitized
        assert redact_value(e1) == sanitized
    finally:
        clear_runtime_secrets()


@pytest.mark.parametrize(
    ("url", "ips", "ports"),
    [
        ("https://nat64a.example/v.mp4", ["64:ff9b::1"], frozenset({443})),
        ("https://nat64b.example/v.mp4", ["64:ff9b:1::1"], frozenset({443})),
        ("https://sixtofour.example/v.mp4", ["2002:c000:0201::1"], frozenset({443})),
        ("https://teredo.example/v.mp4", ["2001:0::1"], frozenset({443})),
        ("https://cgnat.example/v.mp4", ["100.64.10.20"], frozenset({443})),
        ("https://metadata.google.internal/computeMetadata", ["93.184.216.34"], frozenset({443})),
        ("https://metadata.goog/v1", ["93.184.216.34"], frozenset({443})),
        ("https://printer.local/v.mp4", ["93.184.216.34"], frozenset({443})),
        ("https://svc.cluster.internal/v.mp4", ["93.184.216.34"], frozenset({443})),
        ("https://[fe80::1%25eth0]/v.mp4", ["fe80::1%eth0"], frozenset({443})),
        ("https://public.example.com:8443/v.mp4", ["93.184.216.34"], frozenset({443})),
    ],
)
def test_ssrf_blocks_nat64_6to4_teredo_cgnat_zone_metadata_and_ports(
    url: str, ips: list[str], ports: frozenset[int]
) -> None:
    with pytest.raises(SecurityViolationError):
        validate_external_url(url, resolver=lambda _h: ips, allowed_ports=ports)


def test_detect_media_container_mp4_webm_matroska_and_rejections(tmp_path: Path) -> None:
    mp4_file = tmp_path / "ok.mp4"
    mp4_file.write_bytes(_valid_mp4_bytes())
    assert detect_media_container(mp4_file) == "mp4"
    assert detect_media_container(_valid_mp4_bytes()) == "mp4"

    # Compatible brand fallback (major unknown, compat mp42)
    compat_mp4 = (20).to_bytes(4, "big") + b"ftypXXXX\x00\x00\x00\x00mp42"
    assert detect_media_container(compat_mp4) == "mp4"

    assert detect_media_container(_valid_ebml_bytes(b"webm")) == "webm"
    assert detect_media_container(_valid_ebml_bytes(b"matroska")) == "matroska"

    # Reject bad box size, truncated ftyp, unknown brand, bad EBML DocType, missing DocType, text
    for bad in [
        b"short",
        (8).to_bytes(4, "big") + b"ftypisom\x00\x00\x00\x00",
        (5000).to_bytes(4, "big") + b"ftypisom" + b"\x00" * 32,
        (24).to_bytes(4, "big") + b"ftypXXXX\x00\x00\x00\x00YYYYZZZZ",
        _valid_ebml_bytes(b"eviltype"),
        b"\x1a\x45\xdf\xa3\x84\x42\x86\x81\x01" + b"\x00" * 16,  # EBMLVersion only, no DocType
        b"\x1a\x45\xdf\xa3\xff" + b"\x00" * 16,  # indefinite size VINT
        b"#EXTM3U\n#EXT-X-VERSION:3\n" + b"A" * 32,
    ]:
        with pytest.raises(SecurityViolationError):
            detect_media_container(bad)


def test_systemd_credential_validation_and_httpcore_logger_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cred_dir = tmp_path / "creds"
    cred_dir.mkdir()
    (cred_dir / "jenca_api_key").write_text("cred_jenca_super_secret\n", encoding="utf-8")
    monkeypatch.setenv("CREDENTIALS_DIRECTORY", str(cred_dir))
    monkeypatch.setenv("JENCA_API_KEY", "env_fallback_secret")

    assert _read_systemd_credential("jenca_api_key") == "cred_jenca_super_secret"
    # Reject traversal or invalid chars
    assert _read_systemd_credential("../jenca_api_key") is None
    assert _read_systemd_credential("Bad-Name") is None

    cfg = _isolated_settings(tmp_path)
    assert cfg.get_provider_api_key("jenca", "JENCA_API_KEY") == "cred_jenca_super_secret"

    container = build_container(cfg)
    try:
        httpcore_logger = logging.getLogger("httpcore")
        assert any(isinstance(f, SecretRedactingFilter) for f in httpcore_logger.filters)
        # Startup registered video provider secret
        assert "cred_jenca_super_secret" not in redact_secrets("msg cred_jenca_super_secret")
    finally:
        asyncio.run(container.aclose())


# ---------------------------------------------------------------------------
# 2. Zero-Migration Atomic WAI Ledger & Spend Category Partitioning
# ---------------------------------------------------------------------------
def test_canonical_decimal_credits_and_spend_partitioning(tmp_path: Path) -> None:
    assert Decimal("0.00015") == CANONICAL_USD_PER_CREDIT
    assert Decimal("1.05") == JENCA_VND_FX_BUFFER
    assert usd_to_canonical_credits(Decimal("0")) == 0
    assert usd_to_canonical_credits(Decimal("-1")) == 0
    assert usd_to_canonical_credits(Decimal("0.00001")) == 1
    assert usd_to_canonical_credits(Decimal("0.15")) == 1000
    assert usd_to_canonical_credits(Decimal("0.30") * JENCA_VND_FX_BUFFER) == 2100

    cfg = _isolated_settings(
        tmp_path,
        max_credits_per_job=5000,
        daily_credit_cap=15000,
        video_budget_enabled=True,
        video_max_credits_per_job=25000,
        video_daily_credit_cap=100000,
    )
    db = Database(cfg.resolved_db_path())
    assert db.get_schema_version() == SCHEMA_VERSION
    ledger = CreditLedger(db, cfg)

    # Reserve 12000 video_gen credits (exceeds audio 5000 cap, succeeds in video_gen 25000 cap!)
    vg_res = ledger.reserve_with_intent(
        "proj-1",
        "hash-v1",
        "jenca",
        "jenca-kling-v2-std",
        12000,
    )
    assert ledger.daily_spent_or_reserved(spend_category="video_gen") == 12000
    assert ledger.daily_spent_or_reserved(spend_category="audio_llm") == 0
    assert ledger.daily_spent_or_reserved(spend_category="all") == 12000

    # Audio reservation still gets full 5000 cap (no audio starvation!)
    aud_res = ledger.reserve("proj-1", "hash-a1", "elevenlabs_rest", "eleven_v4", 4500, 100)
    assert ledger.daily_spent_or_reserved(spend_category="audio_llm") == 4500
    assert ledger.daily_spent_or_reserved(spend_category="video_gen") == 12000

    # Commit idempotency
    ledger.commit(aud_res, 4200)
    ledger.commit(aud_res, 4200)
    ledger.commit(aud_res, 9999)  # idempotent: keeps original committed value
    assert ledger.get_reservation(aud_res)["actual_credits"] == 4200

    # Video budget disabled blocks paid cloud reservations (never falls back to audio cap)
    cfg_disabled = _isolated_settings(tmp_path, video_budget_enabled=False)
    ledger_disabled = CreditLedger(db, cfg_disabled)
    with pytest.raises(QuotaCapExceededError, match="video_budget_enabled=False"):
        ledger_disabled.reserve_with_intent("proj-2", "h2", "jenca", "m1", 100)

    # Kill switch blocks paid cloud video_gen
    ledger.set_kill_switch(True)
    with pytest.raises(KillSwitchActiveError):
        ledger.reserve_with_intent("proj-2", "h3", "jenca", "m1", 100)
    ledger.set_kill_switch(False)

    # Cleanup
    ledger.release(vg_res)
    db.close_all()


def test_wai_heartbeat_stale_fail_closed_and_operator_reconciliation(tmp_path: Path) -> None:
    cfg = _isolated_settings(tmp_path)
    db = Database(cfg.resolved_db_path())
    ledger = CreditLedger(db, cfg)

    res_id = ledger.reserve_with_intent("proj-wai", "hash-w1", "jenca", "m1", 3000)
    steps = db.list_job_steps_by_stage("video_gen_intent")
    assert len(steps) == 1
    payload = json.loads(steps[0]["payload_json"])
    assert payload["status"] == "DISPATCH_IN_FLIGHT"
    assert payload["reservation_id"] == res_id

    # Age reservation by 600s (>300s audio TTL, <=1200s video_gen TTL) + fresh heartbeat -> skipped
    old_600 = (datetime.now(UTC) - timedelta(seconds=600)).isoformat()
    with db.transaction(immediate=True) as conn:
        conn.execute(
            "UPDATE credit_ledger SET created_at = ? WHERE reservation_id = ?",
            (old_600, res_id),
        )
    ledger.refresh_intent_heartbeat(
        res_id,
        remote_job_id="rem-42",
        poll_cursor={"status_url": "https://api.jenca.ai/v1/jobs/rem-42"},
    )
    assert ledger.reconcile_stale_reservations(ttl_seconds=300) == 0
    assert ledger.get_reservation(res_id)["status"] == "RESERVED"

    # Age created_at (1500s > 1200s) and heartbeat (300s > 120s) -> fail closed UNKNOWN_OUTCOME
    old_1500 = (datetime.now(UTC) - timedelta(seconds=1500)).isoformat()
    old_hb = (datetime.now(UTC) - timedelta(seconds=300)).isoformat()
    with db.transaction(immediate=True) as conn:
        conn.execute(
            "UPDATE credit_ledger SET created_at = ?, updated_at = ? WHERE reservation_id = ?",
            (old_1500, old_1500, res_id),
        )
        step_payload = json.loads(db.get_job_steps(f"vg:{res_id}")[0]["payload_json"])
        step_payload["heartbeat_at"] = old_hb
        conn.execute(
            "UPDATE job_steps SET payload_json = ?, updated_at = ? WHERE job_id = ?",
            (json.dumps(step_payload), old_hb, f"vg:{res_id}"),
        )

    assert ledger.reconcile_stale_reservations(ttl_seconds=300) == 1
    row = ledger.get_reservation(res_id)
    assert row["status"] == "UNKNOWN_OUTCOME"
    # UNKNOWN_OUTCOME MUST still count against video_gen cap
    assert ledger.project_spent_or_reserved("proj-wai", spend_category="video_gen") == 3000

    # Operator can explicitly release verified-unbilled UNKNOWN_OUTCOME with evidence
    op_res = ledger.reconcile_operator_unknown(
        f"vg:{res_id}",
        "release",
        evidence_ref="jenca-dashboard-ticket-991",
        operator_id="admin",
    )
    assert op_res["status"] == "RELEASED"
    assert ledger.project_spent_or_reserved("proj-wai", spend_category="video_gen") == 0

    # Second UNKNOWN_OUTCOME aged > 1800s -> auto-reconciles fail-closed to COMMITTED
    res_id2 = ledger.reserve_with_intent("proj-wai", "hash-w2", "jenca", "m1", 2100)
    ledger.mark_unknown_outcome(res_id2, reason="network_drop_after_post")
    old_2000 = (datetime.now(UTC) - timedelta(seconds=2000)).isoformat()
    with db.transaction(immediate=True) as conn:
        conn.execute(
            "UPDATE credit_ledger SET updated_at = ? WHERE reservation_id = ?",
            (old_2000, res_id2),
        )
        step_payload2 = json.loads(db.get_job_steps(f"vg:{res_id2}")[0]["payload_json"])
        step_payload2["heartbeat_at"] = old_2000
        conn.execute(
            "UPDATE job_steps SET payload_json = ?, updated_at = ? WHERE job_id = ?",
            (json.dumps(step_payload2), old_2000, f"vg:{res_id2}"),
        )
    assert ledger.reconcile_unknown_outcomes(ttl_seconds=1800) == 1
    row2 = ledger.get_reservation(res_id2)
    assert row2["status"] == "COMMITTED"
    assert row2["actual_credits"] == 2100

    # Provisional COMMITTED_FAIL_CLOSED row remains correctable by operator with evidence,
    # whereas an ordinary confirmed COMMITTED row rejects operator reconciliation (HTTP 409).
    op_fix = ledger.reconcile_operator_unknown(
        res_id2,
        "release",
        evidence_ref="jenca-billing-confirmed-unbilled-42",
        operator_id="admin",
    )
    assert op_fix["status"] == "RELEASED"
    assert op_fix["previous_status"] == "COMMITTED"
    # Once a video_gen reservation is RELEASED, late positive commit MUST be rejected.
    with pytest.raises(CreditGovernorError, match="already RELEASED"):
        ledger.commit(res_id2, 2100)

    # Custom step_key="dispatch" provisional COMMITTED_FAIL_CLOSED is still found by stage
    res_disp = ledger.reserve_with_intent(
        "proj-wai", "hash-disp", "jenca", "m1", 900, step_key="dispatch"
    )
    ledger.mark_unknown_outcome(res_disp, reason="net_drop", reported_credits=1200)
    assert ledger.get_reservation(res_disp)["est_credits"] == 1200
    with db.transaction(immediate=True) as conn:
        conn.execute(
            "UPDATE credit_ledger SET updated_at = ? WHERE reservation_id = ?",
            (old_2000, res_disp),
        )
        step_disp = json.loads(db.get_job_steps(f"vg:{res_disp}")[0]["payload_json"])
        step_disp["heartbeat_at"] = old_2000
        conn.execute(
            "UPDATE job_steps SET payload_json = ?, updated_at = ? WHERE job_id = ?",
            (json.dumps(step_disp), old_2000, f"vg:{res_disp}"),
        )
    assert ledger.reconcile_unknown_outcomes(ttl_seconds=1800) == 1
    assert (
        ledger.reconcile_operator_unknown(res_disp, "release", "ev-disp", "admin")[
            "previous_status"
        ]
        == "COMMITTED"
    )

    # After confirmed RELEASED, retrying the SAME project/provider/block_hash succeeds cleanly
    # while preserving prior audit rows, and an active RESERVED intent blocks duplicate dispatch.
    res_retry = ledger.reserve_with_intent("proj-wai", "hash-w2", "jenca", "m1", 2100)
    assert res_retry != res_id2
    with pytest.raises(CreditGovernorError, match="prevents duplicate dispatch"):
        ledger.reserve_with_intent("proj-wai", "hash-w2", "jenca", "m1", 2100)
    ledger.commit(res_retry, 2100)
    with pytest.raises(CreditGovernorError):
        ledger.reconcile_operator_unknown(res_retry, "release", "ev-1", "admin")

    # list_job_steps_by_stage with older_than_iso
    future_iso = (datetime.now(UTC) + timedelta(seconds=60)).isoformat()
    assert len(db.list_job_steps_by_stage("video_gen_intent", older_than_iso=future_iso)) == 4
    db.close_all()


# ---------------------------------------------------------------------------
# 3. Resilience, Video CAS, Guard Downloader, Config & Registry
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_resilience_circuit_breaker_token_bucket_jitter_and_shutdown() -> None:
    now = [100.0]
    cb = SlidingWindowCircuitBreaker(
        window_s=180.0,
        min_samples=5,
        failure_threshold=0.5,
        open_cooldown_s=30.0,
        half_open_successes=2,
        clock=lambda: now[0],
    )
    for _ in range(4):
        cb.record_failure()
    assert cb.state == "closed"
    cb.record_failure()  # 5th sample -> 100% >= 50% -> open
    assert cb.state == "open"
    assert cb.allow_request() is False

    now[0] += 31.0
    allowed1, tok1 = cb.acquire_request_token()
    assert allowed1 is True and tok1 is not None
    assert cb.state == "half_open"
    cb.record_success(probe_token=tok1)
    assert cb.state == "half_open"
    allowed2, tok2 = cb.acquire_request_token()
    assert allowed2 is True and tok2 is not None
    cb.record_success(probe_token=tok2)
    assert cb.state == "closed"

    # Re-open from half_open on failure
    for _ in range(5):
        cb.record_failure()
    now[0] += 31.0
    allowed3, tok3 = cb.acquire_request_token()
    assert allowed3 is True and tok3 is not None
    cb.record_failure(probe_token=tok3)
    assert cb.state == "open"

    # Token bucket & shutdown-interruptible sleep
    tb = AsyncTokenBucket(limit=10, window_s=10.0, clock=lambda: now[0])
    assert tb.capacity == 5.0
    assert abs(tb.rate - 0.85) < 1e-6
    for _ in range(5):
        assert tb.try_acquire()[0] is True
    allowed, retry_s = tb.try_acquire()
    assert allowed is False and retry_s > 0

    evt = asyncio.Event()
    evt.set()
    assert await interruptible_sleep(10.0, shutdown_event=evt) is True
    assert await tb.acquire(1.0, shutdown_event=evt) is False
    assert 0.5 <= decorrelated_jitter_sleep(1.0, base_s=0.5, cap_s=8.0) <= 8.0

    limiter = SlidingWindowRateLimiter(max_requests=2, window_s=60.0, clock=lambda: now[0])
    assert limiter.check("op:probe") == (True, 0)
    assert limiter.check("op:probe") == (True, 0)
    ok, retry_after = limiter.check("op:probe")
    assert ok is False and retry_after >= 1

    bh = VideoGenBulkheads()
    assert bh.max_concurrent_jobs == 3
    assert bh.max_concurrent_downloads == 2
    assert bh.max_concurrent_ffprobe == 2


def test_video_cas_nfc_key_atomic_0444_and_exdev_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cas = VideoContentAddressableStore(tmp_path / "video_cas")
    req_nfc = VideoGenRequest(
        prompt="caf\u00e9 \u06a9\u0627\u0641\u0647\u200c\u06cc مدرن",
        mode="t2v",
        duration_sec=5.0,
    )
    req_nfd = VideoGenRequest(
        prompt="cafe\u0301 \u06a9\u0627\u0641\u0647\u200c\u06cc مدرن",
        mode="t2v",
        duration_sec=5.0000,
    )
    assert req_nfc.prompt != req_nfd.prompt
    key1, seed1 = compute_video_cas_key(provider="jenca", model_id="m1", req=req_nfc)
    key2, seed2 = compute_video_cas_key(provider="jenca", model_id="m1", req=req_nfd)
    assert key1 == key2 and seed1 == seed2
    assert cas.get_key_lock(key1) is cas.get_key_lock(key1)

    src = tmp_path / "raw.mp4"
    src.write_bytes(_valid_mp4_bytes())
    stored = cas.put_file(key1, src, metadata={"provider": "jenca"})
    assert stored.is_file()
    assert (os.stat(stored).st_mode & 0o777) == 0o444
    assert cas.lookup(key1) == stored
    assert cas.read_metadata(key1)["provider"] == "jenca"

    # Hardlink materialization
    plate1 = tmp_path / "plates" / "s01.mp4"
    cas.materialize_plate(key1, plate1)
    assert plate1.read_bytes() == src.read_bytes()

    # EXDEV fallback materialization
    def _raise_exdev(_src: Any, _dst: Any) -> None:
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(os, "link", _raise_exdev)
    plate2 = tmp_path / "plates" / "s02.mp4"
    cas.materialize_plate(key1, plate2)
    assert plate2.read_bytes() == src.read_bytes()


@pytest.mark.asyncio
async def test_guard_ssrf_download_redirects_gzip_size_and_expiry_retry(tmp_path: Path) -> None:
    mp4_data = _valid_mp4_bytes()
    seen_requests: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        host_hdr = request.headers.get("host", "")
        if request.url.path == "/hop1":
            return httpx.Response(302, headers={"Location": "/hop2"})
        if request.url.path == "/hop2":
            return httpx.Response(
                302, headers={"Location": "https://cdn2.example.com/final.mp4"}
            )
        if request.url.path == "/downgrade":
            return httpx.Response(302, headers={"Location": "http://cdn2.example.com/final.mp4"})
        if request.url.path == "/loop":
            return httpx.Response(302, headers={"Location": "/loop"})
        if request.url.path == "/gzip":
            return httpx.Response(
                200,
                headers={"Content-Encoding": "gzip"},
                content=gzip.compress(mp4_data),
            )
        if request.url.path == "/toobig":
            return httpx.Response(200, content=mp4_data + b"\x00" * 2048)
        if request.url.path == "/notvideo":
            return httpx.Response(200, content=b"<html>not a video</html>")
        assert host_hdr in {"cdn1.example.com", "cdn2.example.com"}
        assert "authorization" not in {k.lower() for k in request.headers}
        assert request.headers.get("accept-encoding") == "identity"
        assert request.extensions.get("sni_hostname") in {"cdn1.example.com", "cdn2.example.com"}
        return httpx.Response(200, content=mp4_data)

    transport = httpx.MockTransport(_handler)
    resolver = lambda _h: ["93.184.216.34"]  # noqa: E731

    out = tmp_path / "dl.mp4"
    info = await download_video_ssrf_safe(
        "https://cdn1.example.com/hop1",
        out,
        resolver=resolver,
        transport=transport,
    )
    assert info["container"] == "mp4"
    assert info["redirects"] == 2
    assert out.read_bytes() == mp4_data

    # Reject HTTP downgrade, >3 redirects, gzip encoding, >max_bytes, invalid container
    for bad_path, kw in [
        ("/downgrade", {}),
        ("/loop", {"max_redirects": 3}),
        ("/gzip", {}),
        ("/toobig", {"max_bytes": 512}),
        ("/notvideo", {}),
    ]:
        bad_out = tmp_path / f"bad_{bad_path.strip('/')}.mp4"
        with pytest.raises(SecurityViolationError):
            await download_video_ssrf_safe(
                f"https://cdn1.example.com{bad_path}",
                bad_out,
                resolver=resolver,
                transport=transport,
                **kw,
            )
        assert not bad_out.exists()
        assert not list(tmp_path.glob(f".{bad_out.name}.*.part"))

    # Transient 502 retry before expiry succeeds at 0 credits
    attempts = [0]

    def _flaky_handler(_req: httpx.Request) -> httpx.Response:
        attempts[0] += 1
        if attempts[0] == 1:
            return httpx.Response(502, content=b"bad gateway")
        return httpx.Response(200, content=mp4_data)

    flaky_out = tmp_path / "flaky.mp4"
    res = await download_video_with_expiry_retry(
        "https://cdn1.example.com/final.mp4",
        flaky_out,
        download_url_expires_at=(datetime.now(UTC) + timedelta(seconds=300)).isoformat(),
        resolver=resolver,
        transport=httpx.MockTransport(_flaky_handler),
        backoffs_s=(0.01, 0.01),
    )
    assert attempts[0] == 2
    assert res["container"] == "mp4"

    # Non-200 permanent error raises VideoDownloadError
    with pytest.raises(VideoDownloadError):
        await download_video_with_expiry_retry(
            "https://cdn1.example.com/final.mp4",
            tmp_path / "err404.mp4",
            resolver=resolver,
            transport=httpx.MockTransport(lambda _r: httpx.Response(404)),
            backoffs_s=(0.01,),
        )


def test_override_base_url_ssrf_validation_and_registry_allowlist(tmp_path: Path) -> None:
    cfg = _isolated_settings(tmp_path)
    # Valid HTTPS public override passes
    ok_override = json.dumps({"providers": {"jenca": {"base_url": "https://alt.jenca.ai"}}})
    cat = load_video_providers_catalog(
        cfg,
        override_raw=ok_override,
        resolver=lambda _h: ["93.184.216.34"],
    )
    assert cat.providers["jenca"].base_url == "https://alt.jenca.ai"

    # Bad overrides (HTTP, loopback, non-443 port) rejected before attaching credentials
    for bad_url in [
        "http://api.jenca.ai",
        "https://127.0.0.1/v1",
        "https://api.jenca.ai:8443",
    ]:
        bad_override = json.dumps({"providers": {"jenca": {"base_url": bad_url}}})
        with pytest.raises(SecurityViolationError):
            load_video_providers_catalog(
                cfg,
                override_raw=bad_override,
                resolver=lambda _h: ["93.184.216.34"],
            )

    # Registry rejects adapter outside persiancraft.providers.video_gen.providers.*
    evil_cat = tmp_path / "evil_providers.json"
    evil_cat.write_text(
        json.dumps(
            {
                "providers": {
                    "evil": {
                        "id": "evil",
                        "name": "Evil",
                        "adapter_module": "os",
                        "adapter_class": "system",
                        "billing_mode": "free_local",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SecurityViolationError, match="allowlist"):
        load_video_gen_plugins(PluginRegistry(), cfg, catalog_path=evil_cat)


# ---------------------------------------------------------------------------
# 4. Adapters (blender_local + jenca) & FastAPI Router + Auth + Rate-Limit
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_blender_local_and_jenca_adapters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    blender = BlenderLocalVideoProvider(cat.providers["blender_local"], cfg)
    assert isinstance(blender, MediaProvider)
    assert isinstance(blender, VideoGenProvider)
    assert blender.manifest.kind == PluginKind.MEDIA
    assert blender.manifest.enabled is False
    assert blender.manifest.priority >= 60
    assert blender.healthcheck()["billing_mode"] == "free_local"
    assert blender.validate_asset("logo.png", {"size_bytes": 100})["valid"] is True
    assert blender.probe_l0().ok is True

    # L1 when blender binary absent -> clean ok=False
    monkeypatch.setattr(
        "persiancraft.providers.video_gen.providers.blender_local.shutil.which",
        lambda _b: None,
    )
    l1_missing = await blender.probe_l1()
    assert l1_missing.ok is False and l1_missing.credits_spent == 0

    # L2 is always $0 / 0 credits
    req = VideoGenRequest(prompt="3D cutaway jet engine", mode="t2v", duration_sec=5.0)
    est0 = await blender.estimate_l2(req)
    assert est0.estimated_usd == Decimal("0") and est0.estimated_credits == 0
    sub_b = await blender.submit_job(req)
    assert (await blender.poll_job(sub_b)).status == "queued"

    # Jenca adapter L0 / L1 / L2 / conditioning / submit / poll
    monkeypatch.setenv("JENCA_API_KEY", "test-jenca-" + "00000000")
    cfg_jenca = _isolated_settings(tmp_path)
    jenca_opted_in = cat.providers["jenca"].model_copy(
        update={"extra": {**cat.providers["jenca"].extra, "allow_unverified_contract": True}}
    )

    def _jenca_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"models": [{"id": "jenca-kling-v2-std"}]})
        if request.url.path == "/v1/account":
            return httpx.Response(200, json={"account_id": "acc_1"})
        if request.url.path == "/v1/jobs/estimate":
            return httpx.Response(200, json={"estimated_usd": "0.30"})
        if request.url.path == "/v1/jobs" and request.method == "POST":
            return httpx.Response(202, json={"job_id": "jc_99"})
        if request.url.path == "/v1/jobs/jc_99":
            return httpx.Response(
                200,
                json={
                    "status": "succeeded",
                    "video_url": "https://cdn.jenca.ai/out.mp4",
                    "actual_cost_usd": "0.315",
                },
            )
        return httpx.Response(404)

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(_jenca_handler))
    try:
        jenca = JencaVideoProvider(jenca_opted_in, cfg_jenca, http_client=mock_client)
        assert isinstance(jenca, MediaProvider)
        assert isinstance(jenca, VideoGenProvider)
        fixed_now = datetime(2026, 12, 20, tzinfo=UTC)
        assert is_pricing_stale("2025-01-01", now=fixed_now) is True
        assert is_pricing_stale("2026-12-13", now=fixed_now) is False

        l1 = await jenca.probe_l1()
        assert l1.ok is True and l1.auth_verified is True and l1.credits_spent == 0

        l2 = await jenca.estimate_l2(req, live_estimate=True)
        assert l2.source == "live_estimate_api"
        assert l2.estimated_usd == Decimal("0.315000")
        assert l2.estimated_credits == 2100

        job = await jenca.submit_job(req)
        assert job.remote_job_id == "jc_99"
        poll = await jenca.poll_job(job)
        assert poll.status == "succeeded"
        assert poll.download_url == "https://cdn.jenca.ai/out.mp4"
        assert poll.download_url_expires_at is not None
        assert await jenca.cancel_job(job) is False
        assert jenca.parse_webhook({}, b"") is None
    finally:
        await mock_client.aclose()

    # Jenca conditioning: reject non-image upload, >8MB image, and non-HTTPS V2V
    with pytest.raises(SecurityViolationError, match="images only"):
        validate_jenca_conditioning(
            [
                ConditioningInput(
                    role="first_frame",
                    ref=str(tmp_path / "a.mp4"),
                    mime_type="video/mp4",
                )
            ]
        )
    with pytest.raises(SecurityViolationError, match="external HTTPS"):
        validate_jenca_conditioning(
            [
                ConditioningInput(
                    role="source_video",
                    ref=str(tmp_path / "local.mp4"),
                    mime_type="video/mp4",
                )
            ]
        )
    big_img = tmp_path / "big.png"
    big_img.write_bytes(b"\x89PNG" + b"\x00" * JENCA_MAX_IMAGE_UPLOAD_BYTES)
    with pytest.raises(SecurityViolationError, match="8 MB"):
        validate_jenca_conditioning(
            [ConditioningInput(role="first_frame", ref=str(big_img), mime_type="image/png")]
        )
    good_v2v = validate_jenca_conditioning(
        [
            ConditioningInput(
                role="source_video",
                ref="https://cdn.example.com/plate.mp4",
                mime_type="video/mp4",
            )
        ],
        resolver=lambda _h: ["93.184.216.34"],
    )
    assert good_v2v["video_urls"] == ["https://cdn.example.com/plate.mp4"]


def test_video_providers_router_auth_rate_limit_manifest_and_plugin_patch_guard(
    tmp_path: Path,
) -> None:
    # 1. Auth enforced when auth_disabled_in_tests=False -> 401 without session cookie
    auth_app = create_app(_isolated_settings(tmp_path / "auth", auth_disabled_in_tests=False))
    with TestClient(auth_app) as auth_client:
        assert auth_client.get("/api/v1/video-providers/catalog").status_code == 401
        assert (
            auth_client.post(
                "/api/v1/video-providers/probe",
                json={"provider_id": "jenca", "level": "L0"},
            ).status_code
            == 401
        )

    # 2. Authenticated test app: catalog, probe, quote (CAS hit/miss), quote-manifest 402, PATCH 422
    cfg = _isolated_settings(tmp_path / "main", video_budget_enabled=False)
    app = create_app(cfg)
    with TestClient(app) as client:
        # Immutable plugin config_patch keys return HTTP 422
        for forbidden_key in (
            "base_url",
            "base_url_allowlist",
            "adapter_module",
            "adapter_class",
            "api_key_env",
        ):
            patch_resp = client.patch(
                "/api/v1/plugins/jenca",
                json={"config_patch": {forbidden_key: "https://evil.example"}},
            )
            assert patch_resp.status_code == 422, f"Expected 422 for {forbidden_key}"

        cat_resp = client.get("/api/v1/video-providers/catalog")
        assert cat_resp.status_code == 200
        ids = {p["id"] for p in cat_resp.json()["providers"]}
        assert {"blender_local", "jenca"}.issubset(ids)

        # L0 / L1 / L2 probes spend 0 credits and perform 0 outbound network
        for lvl in ("L0", "L1", "L2"):
            pr = client.post(
                "/api/v1/video-providers/probe",
                json={"provider_id": "jenca", "level": lvl},
            )
            assert pr.status_code == 200
            assert pr.json()["credits_spent"] == 0

        # Unknown provider -> 404
        assert (
            client.post(
                "/api/v1/video-providers/probe",
                json={"provider_id": "no_such_provider", "level": "L0"},
            ).status_code
            == 404
        )

        # Quote miss -> rate card; populate CAS -> quote hit 0 credits!
        q_payload = {
            "provider_id": "jenca",
            "request": {"prompt": "cutaway gearbox", "mode": "t2v", "duration_sec": 5.0},
        }
        q1 = client.post("/api/v1/video-providers/quote", json=q_payload)
        assert q1.status_code == 200
        q1_data = q1.json()
        assert q1_data["cas_hit"] is False
        assert q1_data["estimate"]["estimated_credits"] == 2100

        tmp_mp4 = tmp_path / "cached.mp4"
        tmp_mp4.write_bytes(_valid_mp4_bytes())
        app.state.container.video_cas.put_file(q1_data["cas_key"], tmp_mp4)
        q2 = client.post("/api/v1/video-providers/quote", json=q_payload)
        assert q2.status_code == 200
        assert q2.json()["cas_hit"] is True
        assert q2.json()["estimate"]["estimated_credits"] == 0

        # quote-manifest: free_local + CAS hit bypass video_budget_enabled=False and kill-switch!
        app.state.container.ledger.set_kill_switch(True)
        m_free = client.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "p-free",
                "audio_credits": 500,
                "expected_max_credits": 1000,
                "beats": [
                    {
                        "beat_id": "b1",
                        "provider_id": "blender_local",
                        "request": {"prompt": "3D piston", "mode": "t2v", "duration_sec": 5.0},
                    },
                    {
                        "beat_id": "b2",
                        "provider_id": "jenca",
                        "request": {
                            "prompt": "cutaway gearbox",
                            "mode": "t2v",
                            "duration_sec": 5.0,
                        },
                    },
                ],
            },
        )
        assert m_free.status_code == 200
        assert m_free.json()["video_credits"] == 0
        assert m_free.json()["total_credits"] == 500
        assert m_free.json()["cas_hits"] == 1

        # Uncached paid cloud beat when video_budget_enabled=False -> HTTP 402
        m_paid = client.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "p-paid",
                "audio_credits": 500,
                "beats": [
                    {
                        "beat_id": "b1",
                        "provider_id": "jenca",
                        "request": {"prompt": "uncached scene", "mode": "t2v", "duration_sec": 5.0},
                    }
                ],
            },
        )
        assert m_paid.status_code == 402

        # Rate limiter returns 429 + numeric Retry-After on BOTH /probe AND /quote
        app.state.container.video_rate_limiter = SlidingWindowRateLimiter(
            max_requests=1, window_s=60.0
        )
        assert (
            client.post(
                "/api/v1/video-providers/probe",
                json={"provider_id": "jenca", "level": "L0"},
            ).status_code
            == 200
        )
        rl_probe = client.post(
            "/api/v1/video-providers/probe",
            json={"provider_id": "jenca", "level": "L0"},
        )
        assert rl_probe.status_code == 429
        assert int(rl_probe.headers["Retry-After"]) >= 1

        assert client.post("/api/v1/video-providers/quote", json=q_payload).status_code == 200
        rl_quote = client.post("/api/v1/video-providers/quote", json=q_payload)
        assert rl_quote.status_code == 429
        assert int(rl_quote.headers["Retry-After"]) >= 1

        # Maintenance tick invokes reconcile_unknown_outcomes cleanly
        asyncio.run(_run_maintenance_tick(app.state.container))


class _ChunkedStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self):  # type: ignore[override]
        for chunk in self._chunks:
            yield chunk


@pytest.mark.asyncio
async def test_goal1_edge_branches_blender_jenca_base_guard_and_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    # --- BlenderLocalVideoProvider subprocess ok / nonzero / timeout / poll succeeded ---
    class _FakeProc:
        def __init__(self, rc: int, out: bytes, err: bytes = b"", hang: bool = False) -> None:
            self.returncode: int | None = rc
            self._out = out
            self._err = err
            self._hang = hang
            self.killed = False

        async def communicate(self) -> tuple[bytes, bytes]:
            if self._hang:
                self.returncode = None
                await asyncio.sleep(10.0)
            return self._out, self._err

        def kill(self) -> None:
            self.killed = True
            self.returncode = -9

        async def wait(self) -> int:
            return -9

    blender = BlenderLocalVideoProvider(cat.providers["blender_local"], cfg)
    monkeypatch.setattr(
        "persiancraft.providers.video_gen.providers.blender_local.shutil.which",
        lambda _b: "/usr/bin/blender",
    )

    async def _ok_subproc(*_args: Any, **_kw: Any) -> _FakeProc:
        return _FakeProc(0, b"Blender 4.5.9 LTS\n")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _ok_subproc)
    ok_res = await blender.probe_l1()
    assert ok_res.ok is True and ok_res.auth_verified is True
    assert "4.5.9" in ok_res.details["version"]

    async def _fail_subproc(*_args: Any, **_kw: Any) -> _FakeProc:
        return _FakeProc(1, b"", b"segfault")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fail_subproc)
    fail_res = await blender.probe_l1()
    assert fail_res.ok is False and "segfault" in (fail_res.error or "")

    async def _oserr_subproc(*_args: Any, **_kw: Any) -> _FakeProc:
        raise OSError("exec format error")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _oserr_subproc)
    os_res = await blender.probe_l1()
    assert os_res.ok is False and "exec format error" in (os_res.error or "")

    plate_file = tmp_path / "shot01.mp4"
    plate_file.write_bytes(_valid_mp4_bytes())
    sub_b = await blender.submit_job(
        VideoGenRequest(
            prompt="gear",
            mode="t2v",
            duration_sec=3.0,
            provider_params={"plate_path": str(plate_file)},
        )
    )
    poll_b = await blender.poll_job(sub_b)
    assert poll_b.status == "succeeded"

    # --- Jenca L1 error paths, account 404 vs 401, L2 VND + fallback, base.py retries & CB ---
    monkeypatch.setenv("JENCA_API_KEY", "test-jenca-" + "11111111")
    cfg_j = _isolated_settings(tmp_path)
    jenca_cfg = cat.providers["jenca"].model_copy(
        update={
            "pricing_updated_at": "2020-01-01",
            "extra": {**cat.providers["jenca"].extra, "allow_unverified_contract": True},
        }
    )
    req = VideoGenRequest(
        prompt="cutaway piston",
        mode="flf2v",  # unsupported mode warning in rate card
        model_id="unknown-model",
        duration_sec=4.0,
        seed=42,
    )

    # 1) Account returns 404 -> ok=True, auth_verified=False; VND estimate works; GET retries on 503
    calls = {"models": 0}

    def _jenca_retry_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            calls["models"] += 1
            if calls["models"] == 1:
                return httpx.Response(503, content=b"temp down")
            return httpx.Response(200, json=[{"id": "m1"}])
        if request.url.path == "/v1/account":
            return httpx.Response(404)
        if request.url.path == "/v1/jobs/estimate":
            return httpx.Response(200, json={"estimated_vnd": 25500})
        if request.url.path == "/v1/jobs" and request.method == "POST":
            return httpx.Response(400, text="bad prompt")
        return httpx.Response(500)

    c1 = httpx.AsyncClient(transport=httpx.MockTransport(_jenca_retry_handler))
    try:
        j1 = JencaVideoProvider(jenca_cfg, cfg_j, http_client=c1)
        j1._timeout_profile = j1._timeout_profile.__class__(
            retry_max_attempts=2, retry_base_s=0.005, retry_cap_s=0.01
        )
        l1 = await j1.probe_l1()
        assert l1.ok is True and l1.auth_verified is False and l1.pricing_stale is True
        assert calls["models"] == 2

        l2_vnd = await j1.estimate_l2(req, live_estimate=True)
        assert l2_vnd.source == "live_estimate_api"
        assert l2_vnd.estimated_usd == Decimal("1.050000")

        with pytest.raises(RuntimeError, match="HTTP 400"):
            await j1.submit_job(VideoGenRequest(prompt="x", mode="t2v", duration_sec=3.0, seed=7))
    finally:
        await c1.aclose()

    # 2) Models 401 & Account 401 & L2 fallback on 500 + circuit breaker open
    def _jenca_401_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/v1/account":
            return httpx.Response(401)
        return httpx.Response(500)

    c2 = httpx.AsyncClient(transport=httpx.MockTransport(_jenca_401_handler))
    try:
        j2 = JencaVideoProvider(jenca_cfg, cfg_j, http_client=c2)
        l1_401 = await j2.probe_l1()
        assert l1_401.ok is False and "401" in (l1_401.error or "")

        l2_fb = await j2.estimate_l2(req, live_estimate=True)
        assert l2_fb.source == "rate_card"
        assert any("HTTP 500" in w for w in l2_fb.warnings)

        # Trip circuit breaker
        for _ in range(5):
            j2.circuit_breaker.record_failure()
        l1_cb = await j2.probe_l1()
        assert l1_cb.ok is False and "Circuit breaker" in (l1_cb.error or "")
    finally:
        await c2.aclose()

    # 3) Allowlist violation on base_url rejected in L0
    bad_host_cfg = jenca_cfg.model_copy(update={"base_url": "https://evil.other.example"})
    j_bad = JencaVideoProvider(bad_host_cfg, cfg_j)
    assert j_bad.probe_l0().ok is False

    # --- guard.py streaming chunks, Content-Length cap, empty body, missing Location, shutdown ---
    mp4_bytes = _valid_mp4_bytes()

    def _stream_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/stream":
            return httpx.Response(
                200,
                stream=_ChunkedStream([mp4_bytes[:12], mp4_bytes[12:]]),
            )
        if request.url.path == "/stream-big":
            return httpx.Response(
                200,
                stream=_ChunkedStream([mp4_bytes, b"\x00" * 512]),
            )
        if request.url.path == "/cl-big":
            return httpx.Response(200, headers={"Content-Length": "999999999"}, content=mp4_bytes)
        if request.url.path == "/empty":
            return httpx.Response(200, content=b"")
        if request.url.path == "/noloc":
            return httpx.Response(302)
        return httpx.Response(503)

    st = httpx.MockTransport(_stream_handler)
    resolver = lambda _h: ["93.184.216.34"]  # noqa: E731
    ok_stream = await download_video_ssrf_safe(
        "https://cdn.example.com/stream",
        tmp_path / "streamed.mp4",
        resolver=resolver,
        transport=st,
    )
    assert ok_stream["container"] == "mp4"

    for p, kw in [
        ("/stream-big", {"max_bytes": 128}),
        ("/cl-big", {"max_bytes": 128}),
        ("/empty", {}),
        ("/noloc", {}),
    ]:
        with pytest.raises(SecurityViolationError):
            await download_video_ssrf_safe(
                f"https://cdn.example.com{p}",
                tmp_path / f"f_{p.strip('/')}.mp4",
                resolver=resolver,
                transport=st,
                **kw,
            )

    # Shutdown event aborts download cleanly
    shut = asyncio.Event()
    shut.set()
    with pytest.raises(VideoDownloadError, match="shutdown"):
        await download_video_ssrf_safe(
            "https://cdn.example.com/stream",
            tmp_path / "shut.mp4",
            resolver=resolver,
            transport=st,
            shutdown_event=shut,
        )

    # Expiry already within 30s buffer stops retry immediately after first 503
    with pytest.raises(VideoDownloadError):
        await download_video_with_expiry_retry(
            "https://cdn.example.com/fail503",
            tmp_path / "exp.mp4",
            download_url_expires_at=(datetime.now(UTC) + timedelta(seconds=10)).isoformat(),
            resolver=resolver,
            transport=st,
            backoffs_s=(1.0, 2.0),
        )

    # --- config.py file-based override + invalid overrides ---
    ov_file = tmp_path / "override.json"
    ov_file.write_text(
        json.dumps({"routing_policy": {"max_ai_beats_per_project": 2}}),
        encoding="utf-8",
    )
    cat_ov = load_video_providers_catalog(cfg, override_raw=str(ov_file))
    assert cat_ov.routing_policy.max_ai_beats_per_project == 2

    with pytest.raises(ValueError, match="does not exist"):
        load_video_providers_catalog(cfg, override_raw=str(tmp_path / "missing.json"))
    with pytest.raises(ValueError, match="JSON object"):
        load_video_providers_catalog(cfg, override_raw="[]")

    # --- Router error paths: non-video plugin 404, quote-manifest cap overflows ---
    cfg_caps = _isolated_settings(
        tmp_path / "caps",
        video_budget_enabled=True,
        video_max_credits_per_job=1000,
        video_daily_credit_cap=1000,
    )
    app = create_app(cfg_caps)
    with TestClient(app) as client:
        assert (
            client.post(
                "/api/v1/video-providers/probe",
                json={"provider_id": "hero_art", "level": "L0"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/v1/video-providers/quote-manifest",
                json={
                    "project_id": "p-bad",
                    "beats": [
                        {
                            "beat_id": "b1",
                            "provider_id": "missing_prov",
                            "request": {"prompt": "a", "mode": "t2v", "duration_sec": 3.0},
                        }
                    ],
                },
            ).status_code
            == 422
        )
        # Exceeds job cap + daily cap + expected_max_credits -> 402 with all reasons
        r402 = client.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "p-cap",
                "audio_credits": 200,
                "expected_max_credits": 500,
                "beats": [
                    {
                        "beat_id": "b1",
                        "provider_id": "jenca",
                        "request": {"prompt": "expensive shot", "mode": "t2v", "duration_sec": 5.0},
                    }
                ],
            },
        )
        assert r402.status_code == 402
        reasons = r402.json()["detail"]["reasons"]
        assert len(reasons) >= 3


@pytest.mark.asyncio
async def test_goal1_coderabbit_hardening_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regressions for non-ASCII headers, port 0, half-open CB, shutdown TB, CWE-201 & CAS."""
    raw_hdrs = httpx.Headers(
        [(b"x-opaque", b"\xff\xfe"), (b"authorization", b"Bearer secret_tok_99")]
    )
    redacted_hdrs = redact_value(raw_hdrs)
    assert isinstance(redacted_hdrs, str) and "secret_tok_99" not in redacted_hdrs

    with pytest.raises(SecurityViolationError, match="Port 0"):
        validate_external_url(
            "https://cdn.example.com:0/v.mp4",
            resolver=lambda _h: ["93.184.216.34"],
            allowed_ports=frozenset({443}),
        )

    # Half-open circuit breaker admits at most 1 recovery probe at a time & checks token ownership
    t_cb = [0.0]
    cb2 = SlidingWindowCircuitBreaker(
        min_samples=2,
        failure_threshold=0.5,
        open_cooldown_s=10.0,
        half_open_successes=2,
        clock=lambda: t_cb[0],
    )
    cb2.record_failure()
    cb2.record_failure()
    assert cb2.allow_request() is False
    t_cb[0] = 15.0
    ok1, tok1 = cb2.acquire_request_token()
    assert ok1 is True and tok1 is not None
    assert cb2.allow_request() is False
    # Stale completion / release with wrong token MUST NOT release active probe slot
    cb2.release_half_open_probe(tok1 + 999)
    cb2.record_success(probe_token=tok1 + 999)
    assert cb2.allow_request() is False
    cb2.record_success(probe_token=tok1)
    assert cb2.state == "half_open"
    ok2, tok2 = cb2.acquire_request_token()
    assert ok2 is True and tok2 is not None
    cb2.record_success(probe_token=tok2)
    assert cb2.state == "closed"

    # Token bucket checks shutdown_event before consuming an available token
    tb_sd = AsyncTokenBucket(limit=10, window_s=60.0)
    sd_evt = asyncio.Event()
    sd_evt.set()
    assert await tb_sd.acquire(1.0, shutdown_event=sd_evt) is False

    # CDN redirect MUST clear cookies between hops (CWE-201) & permanent 404 MUST NOT retry
    hop_cookies: list[str] = []

    def _cookie_redirect_handler(request: httpx.Request) -> httpx.Response:
        hop_cookies.append(request.headers.get("cookie", ""))
        if request.url.path == "/hop1.mp4":
            return httpx.Response(
                302,
                headers={
                    "Location": "https://cdn-b.example.com/hop2.mp4",
                    "Set-Cookie": "cdn_session=leaked_val; Path=/",
                },
            )
        return httpx.Response(200, content=_valid_mp4_bytes())

    await download_video_ssrf_safe(
        "https://cdn-a.example.com/hop1.mp4",
        tmp_path / "cookie_hop.mp4",
        resolver=lambda _h: ["93.184.216.34"],
        transport=httpx.MockTransport(_cookie_redirect_handler),
    )
    assert hop_cookies == ["", ""]

    calls_404 = [0]

    def _404_handler(_r: httpx.Request) -> httpx.Response:
        calls_404[0] += 1
        return httpx.Response(404)

    with pytest.raises(VideoDownloadError, match="HTTP 404"):
        await download_video_with_expiry_retry(
            "https://cdn.example.com/missing.mp4",
            tmp_path / "missing.mp4",
            resolver=lambda _h: ["93.184.216.34"],
            transport=httpx.MockTransport(_404_handler),
            backoffs_s=(0.001, 0.001),
        )
    assert calls_404[0] == 1

    # CAS refuses partial orphan .mp4 lacking .meta.json, and repairing with a .webm returns
    # ONLY the exact repaired .webm bytes (never the stale orphan .mp4).
    cas_rep = VideoContentAddressableStore(tmp_path / "cas_repair")
    k_rep, _ = compute_video_cas_key(
        provider="jenca",
        model_id="m1",
        req=VideoGenRequest(prompt="repair test", mode="t2v", duration_sec=2.0),
    )
    orphan_mp4 = cas_rep.target_path(k_rep, ext="mp4")
    orphan_mp4.parent.mkdir(parents=True, exist_ok=True)
    orphan_mp4.write_bytes(_valid_mp4_bytes())
    assert cas_rep.lookup(k_rep) is None
    new_webm_bytes = b"\x1a\x45\xdf\xa3\x93\x42\x82\x84webm" + b"\xab" * 40
    src_rep = tmp_path / "src_rep.webm"
    src_rep.write_bytes(new_webm_bytes)
    stored_webm = cas_rep.put_file(
        k_rep, src_rep, ext="webm", metadata={"billing_mode": "paid_cloud"}
    )
    looked_up = cas_rep.lookup(k_rep)
    assert looked_up == stored_webm and looked_up.suffix == ".webm"
    assert looked_up.read_bytes() == new_webm_bytes
    assert (cas_rep.read_metadata(k_rep) or {}).get("billing_mode") == "paid_cloud"

    # Config rejects mismatched explicit id; registry blocks hijacking built-in hero_art plugin
    cfg_bad = _isolated_settings(tmp_path / "bad_cat")
    with pytest.raises(ValueError, match="does not match"):
        load_video_providers_catalog(
            cfg_bad,
            override_raw=json.dumps({"providers": {"jenca": {"id": "jenca_alt"}}}),
        )
    with pytest.raises(SecurityViolationError, match="collides with existing non-video plugin"):
        from persiancraft.providers.builtin import register_builtin_plugins

        reg_hijack = PluginRegistry()
        register_builtin_plugins(reg_hijack, cfg_bad)
        cat_file = tmp_path / "hijack_cat.json"
        cat_file.write_text(
            json.dumps(
                {
                    "providers": {
                        "hero_art": {
                            "id": "hero_art",
                            "name": "Hijack",
                            "adapter_module": (
                                "persiancraft.providers.video_gen.providers.blender_local"
                            ),
                            "adapter_class": "BlenderLocalVideoProvider",
                            "billing_mode": "free_local",
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        load_video_gen_plugins(reg_hijack, cfg_bad, catalog_path=cat_file)

    # Unpriced paid provider raises explicit ValueError (never silently quotes $0),
    # and control-plane retries recheck circuit breaker before sending a second GET.
    cat_valid = load_video_providers_catalog(cfg_bad)
    unpriced_cfg = cat_valid.providers["jenca"].model_copy(update={"pricing": {}})
    unpriced_jenca = JencaVideoProvider(unpriced_cfg, cfg_bad)
    with pytest.raises(ValueError, match="No rate card pricing"):
        await unpriced_jenca.estimate_l2(
            VideoGenRequest(prompt="unpriced", mode="t2v", duration_sec=3.0)
        )

    get_calls = [0]

    def _503_handler(_r: httpx.Request) -> httpx.Response:
        get_calls[0] += 1
        return httpx.Response(503)

    c_503 = httpx.AsyncClient(transport=httpx.MockTransport(_503_handler))
    try:
        j_cb = JencaVideoProvider(cat_valid.providers["jenca"], cfg_bad, http_client=c_503)
        j_cb._allow_network_in_test = True
        j_cb._timeout_profile = j_cb._timeout_profile.__class__(
            retry_max_attempts=2, retry_base_s=0.001, retry_cap_s=0.002
        )
        # 4 prior failures -> 5th failure on attempt 0 opens breaker -> retry MUST NOT fire
        for _ in range(4):
            j_cb.circuit_breaker.record_failure()
        resp_503 = await j_cb._request_control_plane("GET", "https://api.jenca.ai/v1/models")
        assert resp_503.status_code == 503
        assert get_calls[0] == 1
    finally:
        await c_503.aclose()

    # Jenca rejects negative/NaN actual_cost_usd & non-finite live estimate cleanly
    c_nan = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json={"estimated_usd": "NaN"})
            if r.url.path == "/v1/jobs/estimate"
            else httpx.Response(
                200,
                json={
                    "status": "completed",
                    "video_url": "https://cdn.jenca.ai/o.mp4",
                    "actual_cost_usd": "-1.5",
                },
            )
        )
    )
    try:
        from persiancraft.providers.video_gen.models import SubmittedJob

        j_nan = JencaVideoProvider(cat_valid.providers["jenca"], cfg_bad, http_client=c_nan)
        j_nan._allow_network_in_test = True
        j_nan._settings = cfg_bad.model_copy(update={})
        # Use env key cleanly via monkeypatch-free config test via poll_job & estimate_l2
        j_nan.get_api_key = lambda: "test-jenca-nan-" + "00000000"  # type: ignore[method-assign]
        est_nan = await j_nan.estimate_l2(
            VideoGenRequest(prompt="nan test", mode="t2v", duration_sec=5.0),
            live_estimate=True,
        )
        assert est_nan.source == "rate_card"
        poll_neg = await j_nan.poll_job(
            SubmittedJob(
                provider_id="jenca",
                remote_job_id="jc-neg",
                poll_cursor={"status_url": "https://api.jenca.ai/v1/jobs/jc-neg"},
            )
        )
        assert poll_neg.actual_cost_usd is None
    finally:
        await c_nan.aclose()

    # CDN transient 502 retries and succeeds on 200; expired URL stops retrying before next GET
    calls_502 = [0]

    def _502_then_200(_r: httpx.Request) -> httpx.Response:
        calls_502[0] += 1
        if calls_502[0] == 1:
            return httpx.Response(502)
        return httpx.Response(200, content=_valid_mp4_bytes())

    res_retry_dl = await download_video_with_expiry_retry(
        "https://cdn.example.com/transient.mp4",
        tmp_path / "transient.mp4",
        resolver=lambda _h: ["93.184.216.34"],
        transport=httpx.MockTransport(_502_then_200),
        backoffs_s=(0.001, 0.001),
    )
    assert calls_502[0] == 2 and res_retry_dl["container"] == "mp4"

    exp_calls = [0]

    def _always_503(_r: httpx.Request) -> httpx.Response:
        exp_calls[0] += 1
        return httpx.Response(503)

    already_exp = (datetime.now(UTC) + timedelta(seconds=10)).isoformat()
    with pytest.raises(VideoDownloadError, match="HTTP 503"):
        await download_video_with_expiry_retry(
            "https://cdn.example.com/exp.mp4",
            tmp_path / "exp.mp4",
            download_url_expires_at=already_exp,
            resolver=lambda _h: ["93.184.216.34"],
            transport=httpx.MockTransport(_always_503),
            backoffs_s=(0.001, 0.001),
        )
    assert exp_calls[0] == 1

    # BlenderLocalVideoProvider resolves relative executable outside PATH to absolute path
    fake_bin = tmp_path / "local_blender_stub"
    fake_bin.write_text("#!/bin/sh\necho Blender 4.5.0\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    bl_cfg = cat_valid.providers["blender_local"].model_copy(
        update={"extra": {"blender_bin": "local_blender_stub"}}
    )
    bl_ad = BlenderLocalVideoProvider(bl_cfg, cfg_bad)
    resolved_bin = bl_ad._resolve_blender_bin()
    assert resolved_bin == str(fake_bin.resolve())
    bl_l1 = await bl_ad.probe_l1()
    assert bl_l1.ok is True and "4.5.0" in str(bl_l1.details.get("version", ""))

    # Idle API maintenance tick advances BOTH stale video RESERVED -> UNKNOWN_OUTCOME
    # and expired UNKNOWN_OUTCOME -> provisional COMMITTED_FAIL_CLOSED.
    from persiancraft.api.app import _run_maintenance_tick

    cfg_mt = _isolated_settings(tmp_path / "maint_tick")
    cont_mt = build_container(cfg_mt)
    try:
        r_stale = cont_mt.ledger.reserve_with_intent("proj-mt", "h-stale", "jenca", "m1", 500)
        r_unk = cont_mt.ledger.reserve_with_intent("proj-mt", "h-unk", "jenca", "m1", 700)
        cont_mt.ledger.mark_unknown_outcome(r_unk, reason="timeout")
        old_iso = (datetime.now(UTC) - timedelta(seconds=2400)).isoformat()
        with cont_mt.db.transaction(immediate=True) as conn:
            conn.execute(
                "UPDATE credit_ledger SET created_at = ?, updated_at = ? "
                "WHERE reservation_id IN (?, ?)",
                (old_iso, old_iso, r_stale, r_unk),
            )
            for rid_old in (r_stale, r_unk):
                step_p = json.loads(cont_mt.db.get_job_steps(f"vg:{rid_old}")[0]["payload_json"])
                step_p["heartbeat_at"] = old_iso
                conn.execute(
                    "UPDATE job_steps SET payload_json = ?, updated_at = ? WHERE job_id = ?",
                    (json.dumps(step_p), old_iso, f"vg:{rid_old}"),
                )
        await _run_maintenance_tick(cont_mt)
        assert cont_mt.ledger.get_reservation(r_stale)["status"] == "UNKNOWN_OUTCOME"
        assert cont_mt.ledger.get_reservation(r_unk)["status"] == "COMMITTED"
    finally:
        await cont_mt.aclose()

    # HTTP quote route MUST reject server filesystem path conditioning (CWE-400)
    app_q = create_app(_isolated_settings(tmp_path / "quote_cwe400"))
    with TestClient(app_q) as tc_q:
        r_fs = tc_q.post(
            "/api/v1/video-providers/quote",
            json={
                "provider_id": "jenca",
                "request": {
                    "prompt": "probe fs",
                    "mode": "i2v",
                    "duration_sec": 3.0,
                    "conditioning": [
                        {"role": "first_frame", "ref": "/etc/passwd", "mime_type": "image/png"}
                    ],
                },
            },
        )
        assert r_fs.status_code == 422


@pytest.mark.asyncio
async def test_goal1_cas_base_and_router_branch_coverage(tmp_path: Path) -> None:
    """Cover newly added defensive branches in cas.py, base.py, and router_policy.py."""
    from persiancraft.providers.video_gen.cas import compute_conditioning_digests
    from persiancraft.providers.video_gen.models import VideoProviderModelPricing
    from persiancraft.providers.video_gen.router_policy import _resolve_config_model_id

    # 1. compute_conditioning_digests: https URL, HTTP string ref, size cap, missing, unverified
    small_f = tmp_path / "small.png"
    small_f.write_bytes(b"\x89PNG\r\n\x1a\n1234")
    d_url = compute_conditioning_digests(
        [
            ConditioningInput(
                role="first_frame",
                ref="https://cdn.example.com/a.png",
                mime_type="image/png",
                weight=0.75,
            )
        ]
    )
    assert ":url:" in d_url[0] and ":w=0.7500" in d_url[0]
    d_ref = compute_conditioning_digests(
        [ConditioningInput(role="first_frame", ref=str(small_f), mime_type="image/png")],
        allow_local_files=False,
    )
    assert ":ref:" in d_ref[0]
    missing_cond = ConditioningInput(
        role="first_frame", ref=str(tmp_path / "no.png"), mime_type="image/png"
    )
    d_unver = compute_conditioning_digests(
        [missing_cond],
        allow_local_files=True,
        require_existing_files=False,
    )
    assert ":unverified:" in d_unver[0]
    with pytest.raises(ValueError, match="local file not found"):
        compute_conditioning_digests(
            [
                ConditioningInput(
                    role="first_frame", ref=str(tmp_path / "no.png"), mime_type="image/png"
                )
            ],
            allow_local_files=True,
            require_existing_files=True,
        )
    with pytest.raises(ValueError, match="byte cap"):
        compute_conditioning_digests(
            [ConditioningInput(role="first_frame", ref=str(small_f), mime_type="image/png")],
            allow_local_files=True,
            max_file_bytes=4,
        )

    # 2. VideoCAS legacy .meta.json (ext only, no filename) & unsupported ext rejection
    cas = VideoContentAddressableStore(tmp_path / "cas_legacy")
    k_leg, _ = compute_video_cas_key(
        provider="jenca",
        model_id="m1",
        req=VideoGenRequest(prompt="legacy meta", mode="t2v", duration_sec=2.0),
    )
    leg_mp4 = cas.target_path(k_leg, ext="mp4")
    leg_mp4.parent.mkdir(parents=True, exist_ok=True)
    leg_mp4.write_bytes(_valid_mp4_bytes())
    cas.meta_path(k_leg).write_text(json.dumps({"ext": "mp4"}), encoding="utf-8")
    assert cas.lookup(k_leg) == leg_mp4
    # Traversal in filename metadata is rejected
    cas.meta_path(k_leg).write_text(
        json.dumps({"filename": "../escape.mp4", "ext": "mp4"}), encoding="utf-8"
    )
    assert cas.lookup(k_leg) is None
    with pytest.raises(ValueError, match="Unsupported video CAS extension"):
        cas.put_file(k_leg, small_f, ext="avi")

    # 3. BaseVideoGenAdapter._resolve_model_id & _resolve_config_model_id mode fallbacks
    cfg_s = _isolated_settings(tmp_path / "base_cov")
    cat = load_video_providers_catalog(cfg_s)
    j_cfg = cat.providers["jenca"]
    no_def_cfg = j_cfg.model_copy(
        update={
            "default_model": "",
            "pricing": {
                "only-i2v": VideoProviderModelPricing(
                    usd_per_second=Decimal("0.05"), supported_modes=["i2v"]
                )
            },
        }
    )
    j_no_def = JencaVideoProvider(no_def_cfg, cfg_s)
    assert j_no_def._resolve_model_id(
        VideoGenRequest(prompt="p", mode="i2v", duration_sec=3.0)
    ) == "only-i2v"
    assert (
        _resolve_config_model_id(
            no_def_cfg, VideoGenRequest(prompt="p", mode="i2v", duration_sec=3.0)
        )
        == "only-i2v"
    )
    empty_cfg = j_cfg.model_copy(update={"default_model": "", "pricing": {}})
    assert (
        _resolve_config_model_id(
            empty_cfg, VideoGenRequest(prompt="p", mode="t2v", duration_sec=3.0)
        )
        == "default"
    )
    assert (
        JencaVideoProvider(empty_cfg, cfg_s)._resolve_model_id(
            VideoGenRequest(prompt="p", mode="t2v", duration_sec=3.0)
        )
        == "default"
    )

    # 4. Control-plane retry transport error + half-open probe cancellation release
    def _boom_transport(_r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("mock connect failure")

    c_boom = httpx.AsyncClient(transport=httpx.MockTransport(_boom_transport))
    try:
        j_boom = JencaVideoProvider(j_cfg, cfg_s, http_client=c_boom)
        j_boom._allow_network_in_test = True
        j_boom._timeout_profile = j_boom._timeout_profile.__class__(
            retry_max_attempts=1, retry_base_s=0.001, retry_cap_s=0.002
        )
        with pytest.raises(RuntimeError):
            await j_boom._request_control_plane("GET", "https://api.jenca.ai/v1/models")
    finally:
        await c_boom.aclose()


def test_goal1_coderabbit_round3_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify CodeRabbit Round-3 fixes across video_providers.py, ledger.py, and cas.py."""
    from persiancraft.providers.video_gen.providers.runpod_comfy import (
        validate_comfyui_workflow_single_batch,
    )

    # 1. Ledger: mark_unknown_outcome applies higher reported_credits in UNKNOWN_OUTCOME
    cfg_r3 = _isolated_settings(tmp_path / "r3_ledger_ws")
    db = Database(cfg_r3.resolved_db_path())
    ledger = CreditLedger(db, cfg_r3)
    res_id = ledger.reserve_with_intent(
        "proj-r3-unk",
        "b" * 64,
        "jenca",
        "jenca-v1-fast",
        2000,
    )
    ledger.mark_unknown_outcome(res_id, reason="maintenance_stale")
    assert ledger.get_reservation(res_id)["est_credits"] == 2000  # type: ignore[index]
    # Higher late report MUST raise est_credits in UNKNOWN_OUTCOME
    ledger.mark_unknown_outcome(res_id, reason="download_fail_billed", reported_credits=3000)
    assert ledger.get_reservation(res_id)["est_credits"] == 3000  # type: ignore[index]
    assert ledger.daily_spent_or_reserved(spend_category="video_gen") == 3000
    # Lower / unchanged / None report remains idempotent
    ledger.mark_unknown_outcome(res_id, reason="duplicate_report", reported_credits=2500)
    ledger.mark_unknown_outcome(res_id, reason="duplicate_none")
    assert ledger.get_reservation(res_id)["est_credits"] == 3000  # type: ignore[index]
    # Finalized COMMITTED row cannot be reopened
    ledger.commit(res_id, 3000)
    with pytest.raises(CreditGovernorError, match="Cannot mark reservation"):
        ledger.mark_unknown_outcome(res_id, reason="too_late", reported_credits=4000)

    # 2. CAS lookup(): invalid non-int/bool/negative bytes returns miss and put_file() repairs it
    cas_a = VideoContentAddressableStore(tmp_path / "r3_cas")
    cas_b = VideoContentAddressableStore(tmp_path / "r3_cas")
    src = tmp_path / "r3_clip.mp4"
    src.write_bytes(_valid_mp4_bytes())
    k1, _ = compute_video_cas_key(
        provider="jenca",
        model_id="m1",
        req=VideoGenRequest(prompt="r3 cas bytes test", mode="t2v", duration_sec=2.0),
    )
    stored_a = cas_a.put_file(k1, src, metadata={"provider": "jenca"})
    assert cas_a.lookup(k1) == stored_a
    meta_path = cas_a.meta_path(k1)
    for bad_bytes in ([], "not-an-int", True, -1, 999999):
        os.chmod(meta_path, 0o644)
        meta_path.write_text(
            json.dumps({"filename": stored_a.name, "ext": "mp4", "bytes": bad_bytes}),
            encoding="utf-8",
        )
        assert cas_a.lookup(k1) is None
    # put_file() repairs the corrupt sidecar cleanly
    repaired = cas_a.put_file(k1, src, metadata={"provider": "jenca"})
    assert cas_a.lookup(k1) == repaired

    # 3. CAS put_file(): unique blob path per attempt keeps Writer A intact on Writer B failure
    k2, _ = compute_video_cas_key(
        provider="jenca",
        model_id="m1",
        req=VideoGenRequest(prompt="r3 concurrent writers", mode="t2v", duration_sec=2.0),
    )
    published_a = cas_a.put_file(k2, src, metadata={"provider": "jenca"})
    assert published_a.is_file()
    real_replace = os.replace
    real_lookup = cas_b.lookup
    monkeypatch.setattr(cas_b, "lookup", lambda _k: None)  # simulate Writer B miss before A

    def _fail_meta_replace(src_p: str | os.PathLike[str], dst_p: str | os.PathLike[str]) -> None:
        if str(dst_p).endswith(".meta.json"):
            raise OSError("simulated Writer B sidecar publish failure")
        real_replace(src_p, dst_p)

    monkeypatch.setattr(os, "replace", _fail_meta_replace)
    try:
        with pytest.raises(OSError, match="simulated Writer B"):
            cas_b.put_file(k2, src, metadata={"provider": "jenca"})
    finally:
        monkeypatch.setattr(os, "replace", real_replace)
        monkeypatch.setattr(cas_b, "lookup", real_lookup)
    # Writer A's published blob MUST still exist and lookup cleanly!
    assert published_a.is_file()
    assert cas_a.lookup(k2) == published_a

    # 4. HTTP /quote and /quote-manifest reject conflicting explicit workflow_hash vs graph
    settings = _isolated_settings(tmp_path / "r3_api")
    app = create_app(settings)
    wf_a = {"1": {"class_type": "KSampler", "inputs": {"seed": 1, "batch_size": 1}}}
    wf_b = {"1": {"class_type": "KSampler", "inputs": {"seed": 2, "batch_size": 1}}}
    hash_a = validate_comfyui_workflow_single_batch(wf_a)
    hash_b = validate_comfyui_workflow_single_batch(wf_b)
    assert hash_a != hash_b

    with TestClient(app) as client:
        # Seed CAS with graph A using the adapter's resolved model ID
        runpod_adapter = app.state.container.registry.get("runpod_comfy")
        req_a = VideoGenRequest(
            prompt="runpod graph test",
            mode="t2v",
            duration_sec=5.0,
            provider_params={"workflow": wf_a},
        )
        runpod_model = runpod_adapter._resolve_model_id(req_a)
        key_a, _ = compute_video_cas_key(
            provider="runpod_comfy",
            model_id=runpod_model,
            req=req_a,
            workflow_hash=hash_a,
        )
        app.state.container.video_cas.put_file(key_a, src)

        # Supplying graph B with hash_a MUST return HTTP 422 (never 0-credit hit for A!)
        bad_q = client.post(
            "/api/v1/video-providers/quote",
            json={
                "provider_id": "runpod_comfy",
                "workflow_hash": hash_a,
                "request": {
                    "prompt": "runpod graph test",
                    "mode": "t2v",
                    "duration_sec": 5.0,
                    "provider_params": {"workflow": wf_b},
                },
            },
        )
        assert bad_q.status_code == 422, bad_q.text
        assert "workflow_hash" in bad_q.text

        bad_qm = client.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "proj-r3-wf",
                "beats": [
                    {
                        "beat_id": "b1",
                        "provider_id": "runpod_comfy",
                        "workflow_hash": hash_a,
                        "request": {
                            "prompt": "runpod graph test",
                            "mode": "t2v",
                            "duration_sec": 5.0,
                            "provider_params": {"workflow": wf_b},
                        },
                    }
                ],
            },
        )
        assert bad_qm.status_code == 422, bad_qm.text
        assert "workflow_hash" in bad_qm.text

        # Matching explicit hash_a with graph A on /quote-manifest returns HTTP 200 + CAS hit
        ok_qm = client.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "proj-r3-wf",
                "beats": [
                    {
                        "beat_id": "b1",
                        "provider_id": "runpod_comfy",
                        "workflow_hash": hash_a,
                        "request": {
                            "prompt": "runpod graph test",
                            "mode": "t2v",
                            "duration_sec": 5.0,
                            "provider_params": {"workflow": wf_a},
                        },
                    }
                ],
            },
        )
        assert ok_qm.status_code == 200, ok_qm.text
        assert ok_qm.json()["beats"][0]["cas_hit"] is True

        # Matching explicit hash_a with graph A succeeds and hits CAS
        ok_match = client.post(
            "/api/v1/video-providers/quote",
            json={
                "provider_id": "runpod_comfy",
                "workflow_hash": hash_a,
                "request": {
                    "prompt": "runpod graph test",
                    "mode": "t2v",
                    "duration_sec": 5.0,
                    "provider_params": {"workflow": wf_a},
                },
            },
        )
        assert ok_match.status_code == 200, ok_match.text
        assert ok_match.json()["cas_hit"] is True

        # Hash-only lookup (no workflow graph supplied) still works cleanly
        ok_hash_only = client.post(
            "/api/v1/video-providers/quote",
            json={
                "provider_id": "runpod_comfy",
                "workflow_hash": hash_a,
                "request": {
                    "prompt": "runpod graph test",
                    "mode": "t2v",
                    "duration_sec": 5.0,
                },
            },
        )
        assert ok_hash_only.status_code == 200, ok_hash_only.text
        assert ok_hash_only.json()["cas_hit"] is True
