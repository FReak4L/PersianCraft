"""Video generation security (redaction, SSRF, containers, credentials) and WAI ledger."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from urllib.parse import quote, quote_plus

import httpx
import pytest
from pydantic import SecretStr

from persiancraft.core.container import build_container
from persiancraft.core.db import SCHEMA_VERSION, Database
from persiancraft.core.ledger import (
    CANONICAL_USD_PER_CREDIT,
    CreditGovernorError,
    CreditLedger,
    KillSwitchActiveError,
    QuotaCapExceededError,
    usd_to_canonical_credits,
)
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
from persiancraft.core.settings import _read_systemd_credential

from ._helpers import isolated_settings, valid_ebml_bytes, valid_mp4_bytes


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
    mp4_file.write_bytes(valid_mp4_bytes())
    assert detect_media_container(mp4_file) == "mp4"
    assert detect_media_container(valid_mp4_bytes()) == "mp4"

    # Compatible brand fallback (major unknown, compat mp42)
    compat_mp4 = (20).to_bytes(4, "big") + b"ftypXXXX\x00\x00\x00\x00mp42"
    assert detect_media_container(compat_mp4) == "mp4"

    assert detect_media_container(valid_ebml_bytes(b"webm")) == "webm"
    assert detect_media_container(valid_ebml_bytes(b"matroska")) == "matroska"

    # Reject bad box size, truncated ftyp, unknown brand, bad EBML DocType, missing DocType, text
    for bad in [
        b"short",
        (8).to_bytes(4, "big") + b"ftypisom\x00\x00\x00\x00",
        (5000).to_bytes(4, "big") + b"ftypisom" + b"\x00" * 32,
        (24).to_bytes(4, "big") + b"ftypXXXX\x00\x00\x00\x00YYYYZZZZ",
        valid_ebml_bytes(b"eviltype"),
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
    (cred_dir / "wavespeed_api_key").write_text("cred_ws_super_secret\n", encoding="utf-8")
    (tmp_path / "wavespeed_api_key").write_text("traversal_secret\n", encoding="utf-8")
    (cred_dir / "Bad-Name").write_text("invalid_name_secret\n", encoding="utf-8")
    monkeypatch.setenv("CREDENTIALS_DIRECTORY", str(cred_dir))
    monkeypatch.setenv("WAVESPEED_API_KEY", "env_fallback_secret")

    assert _read_systemd_credential("wavespeed_api_key") == "cred_ws_super_secret"
    # Reject traversal or invalid chars even when target files exist on disk
    assert _read_systemd_credential("../wavespeed_api_key") is None
    assert _read_systemd_credential("Bad-Name") is None

    cfg = isolated_settings(tmp_path)
    assert cfg.get_provider_api_key("wavespeed", "WAVESPEED_API_KEY") == "cred_ws_super_secret"

    httpcore_logger = logging.getLogger("httpcore")
    orig_filters = list(httpcore_logger.filters)
    httpcore_logger.filters[:] = []
    container = None
    try:
        assert not any(isinstance(f, SecretRedactingFilter) for f in httpcore_logger.filters)
        container = build_container(cfg)
        assert any(isinstance(f, SecretRedactingFilter) for f in httpcore_logger.filters)
        # Startup registered video provider secret
        assert "cred_ws_super_secret" not in redact_secrets("msg cred_ws_super_secret")
    finally:
        httpcore_logger.filters[:] = orig_filters
        if container is not None:
            asyncio.run(container.aclose())


def test_canonical_decimal_credits_and_spend_partitioning(tmp_path: Path) -> None:
    assert Decimal("0.00015") == CANONICAL_USD_PER_CREDIT
    assert usd_to_canonical_credits(Decimal("0")) == 0
    assert usd_to_canonical_credits(Decimal("-1")) == 0
    assert usd_to_canonical_credits(Decimal("0.00001")) == 1
    assert usd_to_canonical_credits(Decimal("0.15")) == 1000
    assert usd_to_canonical_credits(Decimal("0.30")) == 2000

    cfg = isolated_settings(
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
        "wavespeed",
        "wavespeed-ai/wan-2.2/t2v-720p-ultra-fast",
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
    cfg_disabled = isolated_settings(tmp_path, video_budget_enabled=False)
    ledger_disabled = CreditLedger(db, cfg_disabled)
    with pytest.raises(QuotaCapExceededError, match="video_budget_enabled=False"):
        ledger_disabled.reserve_with_intent("proj-2", "h2", "wavespeed", "m1", 100)

    # Kill switch blocks paid cloud video_gen
    ledger.set_kill_switch(True)
    with pytest.raises(KillSwitchActiveError):
        ledger.reserve_with_intent("proj-2", "h3", "wavespeed", "m1", 100)
    ledger.set_kill_switch(False)

    # Cleanup
    ledger.release(vg_res)
    db.close_all()


def test_wai_heartbeat_stale_fail_closed_and_operator_reconciliation(tmp_path: Path) -> None:
    cfg = isolated_settings(tmp_path)
    db = Database(cfg.resolved_db_path())
    ledger = CreditLedger(db, cfg)

    res_id = ledger.reserve_with_intent("proj-wai", "hash-w1", "wavespeed", "m1", 3000)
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
        poll_cursor={"status_url": "https://api.wavespeed.ai/api/v3/predictions/rem-42/result"},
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
        evidence_ref="wavespeed-dashboard-ticket-991",
        operator_id="admin",
    )
    assert op_res["status"] == "RELEASED"
    assert ledger.project_spent_or_reserved("proj-wai", spend_category="video_gen") == 0

    # Second UNKNOWN_OUTCOME aged > 1800s -> auto-reconciles fail-closed to COMMITTED
    res_id2 = ledger.reserve_with_intent("proj-wai", "hash-w2", "wavespeed", "m1", 2100)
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
        evidence_ref="wavespeed-billing-confirmed-unbilled-42",
        operator_id="admin",
    )
    assert op_fix["status"] == "RELEASED"
    assert op_fix["previous_status"] == "COMMITTED"
    # Once a video_gen reservation is RELEASED, late positive commit MUST be rejected.
    with pytest.raises(CreditGovernorError, match="already RELEASED"):
        ledger.commit(res_id2, 2100)

    # Custom step_key="dispatch" provisional COMMITTED_FAIL_CLOSED is still found by stage
    res_disp = ledger.reserve_with_intent(
        "proj-wai", "hash-disp", "wavespeed", "m1", 900, step_key="dispatch"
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
    res_retry = ledger.reserve_with_intent("proj-wai", "hash-w2", "wavespeed", "m1", 2100)
    assert res_retry != res_id2
    with pytest.raises(CreditGovernorError, match="prevents duplicate dispatch"):
        ledger.reserve_with_intent("proj-wai", "hash-w2", "wavespeed", "m1", 2100)
    ledger.commit(res_retry, 2100)
    with pytest.raises(CreditGovernorError):
        ledger.reconcile_operator_unknown(res_retry, "release", "ev-1", "admin")

    # list_job_steps_by_stage with older_than_iso
    future_iso = (datetime.now(UTC) + timedelta(seconds=60)).isoformat()
    assert len(db.list_job_steps_by_stage("video_gen_intent", older_than_iso=future_iso)) == 4
    db.close_all()


def test_ledger_commit_reserved_requires_live_reserved_lease(tmp_path: Path) -> None:
    """commit_reserved enforces live RESERVED lease; UNKNOWN_OUTCOME uses commit() reconcile."""
    cfg = isolated_settings(tmp_path / "commit_res_lease")
    db = Database(cfg.resolved_db_path())
    try:
        ledger = CreditLedger(db, cfg)
        res_id = ledger.reserve_with_intent("proj-settle-lease", "e" * 64, "fal", "kling", 150)
        ledger.mark_unknown_outcome(res_id, reason="lease_lost_before_commit")
        with pytest.raises(CreditGovernorError, match="RESERVED"):
            ledger.commit_reserved(res_id, 150)
        ledger.commit(res_id, 150)
        row = ledger.get_reservation(res_id)
        assert row is not None and row["status"] == "COMMITTED"
    finally:
        db.close_all()
