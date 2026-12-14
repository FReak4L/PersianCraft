"""Tests for persiancraft.core.security."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from persiancraft.core.container import build_container
from persiancraft.core.db import Database
from persiancraft.core.domain import (
    AdCampaignSpec,
    BrandKitSpec,
    OverlayLayerSpec,
    OverlayLayerType,
    ProjectMeta,
)
from persiancraft.core.security import (
    SecretRedactingFilter,
    SecurityViolationError,
    clear_revoked_tokens,
    clear_runtime_secrets,
    generate_csrf_token,
    hash_password,
    is_token_revoked,
    redact_secrets,
    redact_value,
    register_runtime_secret,
    revoke_session_token,
    sanitize_script_text,
    sign_session_token,
    validate_external_url,
    validate_upload_bytes,
    verify_csrf_token,
    verify_password,
    verify_session_token,
)
from persiancraft.core.settings import Settings


def test_redact_secrets_patterns_and_runtime_values() -> None:
    clear_runtime_secrets()
    custom_val = "my_super_custom_runtime_val_999"
    fake_sk = "sk_" + "live_" + "1234567890abcdef"
    fake_el = "el_" + "prod_" + "9876543210"
    fake_jwt = "eyJ" + "hbGciOiJIUzI1NiJ9.payload.sig"
    register_runtime_secret(custom_val)
    try:
        sample = (
            "headers={'xi-api-key': 'abc123xyz', 'Authorization': 'Bearer tok_999_abc'} "
            f"raw Bearer {fake_jwt} "
            f"keys {fake_sk} {fake_el} "
            f"custom={custom_val}"
        )
        redacted = redact_secrets(sample)
        assert "abc123xyz" not in redacted
        assert "tok_999_abc" not in redacted
        assert fake_jwt.split(".")[0] not in redacted
        assert fake_sk not in redacted
        assert fake_el not in redacted
        assert custom_val not in redacted
        assert "[REDACTED]" in redacted
    finally:
        clear_runtime_secrets()


def test_secret_redacting_log_filter() -> None:
    flt = SecretRedactingFilter()
    fake_hdr = "hdr_" + "value_42"
    fake_sk = "sk_" + "test_" + "123456789"
    record = logging.LogRecord(
        name="persiancraft.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Upstream call failed with xi-api-key=%s and %s",
        args=(fake_hdr, fake_sk),
        exc_info=None,
    )
    record.exc_text = "Traceback: Authorization: Bearer top_secret_jwt"

    assert flt.filter(record) is True
    assert fake_hdr not in record.msg
    assert fake_sk not in record.msg
    assert record.args is None
    assert "top_secret_jwt" not in (record.exc_text or "")


def test_argon2_password_hashing_and_verification() -> None:
    raw_pw = "PersianCraft-2026-Strong!Pass"
    pw_hash = hash_password(raw_pw)
    assert pw_hash.startswith("$argon2")
    assert verify_password(pw_hash, raw_pw) is True
    assert verify_password(pw_hash, "wrong-value") is False
    assert verify_password("not-a-valid-hash", raw_pw) is False
    assert verify_password(pw_hash, "") is False

    with pytest.raises(ValueError):
        hash_password("")


def test_session_token_sign_verify_and_expiry() -> None:
    signing_key = "unit-test-hmac-signing-key-32bytes!"
    token = sign_session_token("admin", signing_key, ttl_seconds=60)
    assert verify_session_token(token, signing_key) == "admin"

    # Wrong signing key
    assert verify_session_token(token, "wrong-signing-key") is None

    # Tampered signature or payload
    payload_b64, sig_b64 = token.split(".")
    tampered_sig = f"{payload_b64}.{sig_b64[:-1]}{'A' if sig_b64[-1] != 'A' else 'B'}"
    assert verify_session_token(tampered_sig, signing_key) is None
    assert verify_session_token("malformed-no-dot", signing_key) is None

    # Expired token
    expired = sign_session_token("admin", signing_key, ttl_seconds=-1)
    assert verify_session_token(expired, signing_key) is None


def test_csrf_token_generation_and_verification() -> None:
    signing_key = "csrf-signing-key-32bytes-unittest!"
    sess_a = sign_session_token("alice", signing_key, ttl_seconds=60)
    sess_b = sign_session_token("bob", signing_key, ttl_seconds=60)

    csrf = generate_csrf_token(sess_a, signing_key)
    assert verify_csrf_token(csrf, sess_a, signing_key) is True
    assert verify_csrf_token(csrf, sess_b, signing_key) is False
    assert verify_csrf_token(csrf, sess_a, "other-key") is False
    assert verify_csrf_token("bad.token", sess_a, signing_key) is False


@pytest.mark.parametrize(
    ("url", "resolved_ips"),
    [
        ("https://api.elevenlabs.io/v1/tts", ["104.18.10.20"]),
        ("https://cdn.example.com/asset.png", ["2606:2800:220:1:248:1893:25c8:1946"]),
        ("https://public.example.org/data", "93.184.216.34"),
    ],
)
def test_validate_external_url_allows_public_https(url: str, resolved_ips: object) -> None:
    result = validate_external_url(url, resolver=lambda _host: resolved_ips)
    assert result == url


@pytest.mark.parametrize(
    ("url", "resolved_ips"),
    [
        # Non-HTTPS schemes
        ("http://example.com/resource", ["93.184.216.34"]),
        ("file:///etc/passwd", ["93.184.216.34"]),
        ("ftp://example.com/file", ["93.184.216.34"]),
        # Embedded credentials
        ("https://user:pass@example.com/secret", ["93.184.216.34"]),
        # Loopback
        ("https://localhost/admin", ["127.0.0.1"]),
        ("https://sub.localhost/admin", ["93.184.216.34"]),
        ("https://127.0.0.1/admin", ["127.0.0.1"]),
        ("https://127.10.20.30/admin", ["127.10.20.30"]),
        ("https://[::1]/admin", ["::1"]),
        # RFC1918 private networks
        ("https://internal.example/a", ["10.0.0.5"]),
        ("https://internal.example/b", ["172.16.4.12"]),
        ("https://internal.example/c", ["192.168.1.50"]),
        # Cloud metadata & link-local
        ("https://metadata.example/latest", ["169.254.169.254"]),
        ("https://linklocal.example/v6", ["fe80::1"]),
        # IPv6 ULA, unspecified, multicast, IPv4-mapped IPv6
        ("https://ula.example/", ["fc00::1"]),
        ("https://ula2.example/", ["fd12:3456:789a::1"]),
        ("https://unspec.example/", ["0." + "0.0.0"]),
        ("https://unspec6.example/", ["::"]),
        ("https://mcast.example/", ["224.0.0.1"]),
        ("https://mcast6.example/", ["ff02::1"]),
        ("https://mapped.example/", ["::ffff:169.254.169.254"]),
        # Mixed public + private IP (DNS rebinding protection)
        ("https://dual.example/", ["93.184.216.34", "10.0.0.1"]),
        # IPv6 site-local fec0::/10, non-global documentation/CGNAT, and invalid ports
        ("https://sitelocal.example/", ["fec0::1"]),
        ("https://docv6.example/", ["2001:db8::1"]),
        ("https://cgnat.example/", ["100.64.0.1"]),
        ("https://example.com:99999/badport", ["93.184.216.34"]),
        ("https://example.com:notaport/badport", ["93.184.216.34"]),
    ],
)
def test_validate_external_url_blocks_ssrf(url: str, resolved_ips: list[str]) -> None:
    with pytest.raises(SecurityViolationError):
        validate_external_url(url, resolver=lambda _host: resolved_ips)


def test_sanitize_script_text_preserves_persian_zwnj_and_strips_hazards() -> None:
    raw = (
        "سلام <b>دوستان</b>!\r\n"
        "می\u200cخواهم <script>alert('xss')</script>درباره\u200cی "
        "\u202eاختلال\u202c و \u2066هوش مصنوعی\u2069 صحبت کنم.\x00\x07\x1b"
    )
    cleaned = sanitize_script_text(raw, max_chars=2500)
    assert "می\u200cخواهم" in cleaned
    assert "درباره\u200cی" in cleaned
    assert "\n" in cleaned
    assert "<b>" not in cleaned
    assert "script" not in cleaned
    assert "alert" not in cleaned
    for bidi_cp in (*range(0x202A, 0x202F), *range(0x2066, 0x206A)):
        assert chr(bidi_cp) not in cleaned
    assert "\x00" not in cleaned
    assert "\x07" not in cleaned
    assert "\x1b" not in cleaned

    with pytest.raises(SecurityViolationError):
        sanitize_script_text("الف" * 50, max_chars=20)


@pytest.mark.parametrize(
    ("filename", "payload", "expected_ext", "expected_mime"),
    [
        ("logo.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 16, "png", "image/png"),
        ("photo.jpg", b"\xff\xd8\xff\xe0" + b"\x00" * 16, "jpg", "image/jpeg"),
        ("sticker.webp", b"RIFF\x24\x00\x00\x00WEBP" + b"\x00" * 8, "webp", "image/webp"),
        ("voice.wav", b"RIFF\x24\x00\x00\x00WAVEfmt ", "wav", "audio/wav"),
        ("track.mp3", b"ID3\x03\x00\x00\x00\x00\x00\x00", "mp3", "audio/mpeg"),
        ("raw.mp3", b"\xff\xfb\x90\x00" + b"\x00" * 16, "mp3", "audio/mpeg"),
        ("master.flac", b"fLaC\x00\x00\x00\x22" + b"\x00" * 16, "flac", "audio/flac"),
        ("clip.mp4", b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00", "mp4", "video/mp4"),
        (
            "icon.svg",
            b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><circle r="4"/></svg>',
            "svg",
            "image/svg+xml",
        ),
    ],
)
def test_validate_upload_bytes_valid_formats(
    filename: str,
    payload: bytes,
    expected_ext: str,
    expected_mime: str,
) -> None:
    uuid_name, mime = validate_upload_bytes(filename, payload)
    assert mime == expected_mime
    assert uuid_name.endswith(f".{expected_ext}")
    assert len(uuid_name.split(".")[0]) == 32


@pytest.mark.parametrize(
    "bad_filename",
    [
        "../evil.png",
        "dir/file.png",
        r"dir\file.png",
        ".hidden.png",
        " .hidden.png",
        "a\x00.png",
        "",
    ],
)
def test_validate_upload_bytes_rejects_bad_filenames(bad_filename: str) -> None:
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8
    with pytest.raises(SecurityViolationError):
        validate_upload_bytes(bad_filename, png_bytes)


def test_validate_upload_bytes_rejects_empty_oversize_and_unknown_magic() -> None:
    with pytest.raises(SecurityViolationError):
        validate_upload_bytes("empty.png", b"")

    with pytest.raises(SecurityViolationError):
        validate_upload_bytes("big.png", b"\x89PNG\r\n\x1a\n" + b"A" * 200, max_bytes=100)

    with pytest.raises(SecurityViolationError):
        validate_upload_bytes("fake.png", b"<html>not a png</html>")

    # UTF-16LE BOM HTML MUST NOT be misclassified as raw MP3 sync
    utf16le_html = b"\xff\xfe" + "<html><script>alert(1)</script></html>".encode("utf-16-le")
    with pytest.raises(SecurityViolationError):
        validate_upload_bytes("bom.html", utf16le_html)

    # Spoofed ftyp with non-ISOBMFF brand MUST NOT be misclassified as MP4
    with pytest.raises(SecurityViolationError):
        validate_upload_bytes("spoof.mp4", b"XXXXftyp<script>alert(1)</script>")


@pytest.mark.parametrize(
    "evil_svg",
    [
        b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>',
        b'<svg xmlns="http://www.w3.org/2000/svg"><a href="javascript:alert(1)">x</a></svg>',
        b'<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)"><rect/></svg>',
        b'<svg xmlns="http://www.w3.org/2000/svg"><foreignObject><div>x</div></foreignObject></svg>',
        b'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">'
        b'<image xlink:href="http://evil.example/p.png"/></svg>',
        b'<svg xmlns="http://www.w3.org/2000/svg"><iframe src="https://evil.example"/></svg>',
        # DTD / XXE / entity injection
        b'<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://evil.example/dtd">'
        b'<svg xmlns="http://www.w3.org/2000/svg"><rect/></svg>',
        b'<!DOCTYPE svg [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
        b'<svg xmlns="http://www.w3.org/2000/svg"><text>&xxe;</text></svg>',
        # Malformed XML
        b'<svg xmlns="http://www.w3.org/2000/svg"><rect></svg>',
        # Forbidden active tags: style, animate, set, use, object, embed
        b'<svg xmlns="http://www.w3.org/2000/svg"><style>body{background:url(http://evil)}</style></svg>',
        (
            b'<svg xmlns="http://www.w3.org/2000/svg">'
            b'<animate attributeName="href" to="javascript:alert(1)"/></svg>'
        ),
        (
            b'<svg xmlns="http://www.w3.org/2000/svg">'
            b'<set attributeName="onmouseover" to="alert(1)"/></svg>'
        ),
        b'<svg xmlns="http://www.w3.org/2000/svg"><use href="#icon"/></svg>',
        b'<svg xmlns="http://www.w3.org/2000/svg"><object data="x"/></svg>',
        b'<svg xmlns="http://www.w3.org/2000/svg"><embed src="x"/></svg>',
        # HTML-entity encoded & forbidden URI schemes (data:, vbscript:, file:, //)
        b'<svg xmlns="http://www.w3.org/2000/svg"><a href="&#x6a;avascript:alert(1)">x</a></svg>',
        b'<svg xmlns="http://www.w3.org/2000/svg"><a href="vbscript:msgbox(1)">x</a></svg>',
        (
            b'<svg xmlns="http://www.w3.org/2000/svg">'
            b'<image href="data:image/svg+xml;base64,PHN2Zz4="/></svg>'
        ),
        b'<svg xmlns="http://www.w3.org/2000/svg"><image href="//evil.example/p.png"/></svg>',
        b'<svg xmlns="http://www.w3.org/2000/svg"><image href="file:///etc/passwd"/></svg>',
        # CSS backslash escapes and CSS comments in inline style (fail closed)
        b'<svg xmlns="http://www.w3.org/2000/svg"><rect style="fill:\\75 rl(#x)"/></svg>',
        b'<svg xmlns="http://www.w3.org/2000/svg"><rect style="fill:u/**/rl(#x)"/></svg>',
        b'<svg xmlns="http://www.w3.org/2000/svg"><rect style="fill:u\\\nrl(#x)"/></svg>',
    ],
)
def test_validate_upload_bytes_rejects_xss_svgs(evil_svg: bytes) -> None:
    with pytest.raises(SecurityViolationError):
        validate_upload_bytes("vector.svg", evil_svg)


@pytest.mark.parametrize(
    "valid_svg",
    [
        b'<!-- logo --><svg xmlns="http://www.w3.org/2000/svg"><rect/></svg>',
        (
            b'<?xml version="1.0" encoding="UTF-8"?>\n'
            b"<!-- generated logo -->\n"
            b'<svg xmlns="http://www.w3.org/2000/svg"><rect width="10" height="10"/></svg>'
        ),
        b'<s:svg xmlns:s="http://www.w3.org/2000/svg"><s:rect/></s:svg>',
        (
            b'\xef\xbb\xbf<?xml version="1.0"?><!-- ns comment -->'
            b'<s:svg xmlns:s="http://www.w3.org/2000/svg"><s:rect width="8" height="8"/></s:svg>'
        ),
    ],
)
def test_validate_upload_bytes_accepts_svg_xml_prolog_comments_and_ns_prefix(
    valid_svg: bytes,
) -> None:
    uuid_name, mime = validate_upload_bytes("logo.svg", valid_svg)
    assert uuid_name.endswith(".svg")
    assert mime == "image/svg+xml"


@pytest.mark.parametrize(
    "bad_prolog_svg",
    [
        b'<!-- ok --><svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>',
        b'<!-- ok --><s:svg xmlns:s="http://www.w3.org/2000/svg"><s:script>alert(1)</s:script></s:svg>',
        (
            b'<?xml version="1.0"?><!-- ok -->'
            b'<s:svg xmlns:s="http://www.w3.org/2000/svg" onload="alert(1)"><s:rect/></s:svg>'
        ),
        b'<!-- ok --><html xmlns="http://www.w3.org/1999/xhtml"><svg/></html>',
        b'<?php echo 1; ?><svg xmlns="http://www.w3.org/2000/svg"><rect/></svg>',
    ],
)
def test_validate_upload_bytes_rejects_prolog_wrapped_xss_and_non_svg(
    bad_prolog_svg: bytes,
) -> None:
    with pytest.raises(SecurityViolationError):
        validate_upload_bytes("evil.svg", bad_prolog_svg)


def test_production_settings_fail_closed_and_systemd_admin_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Production with default dev secret MUST fail closed
    with pytest.raises(ValidationError, match="session_secret"):
        Settings(env="production")

    # Production with short secret (< 32 chars) MUST fail closed
    with pytest.raises(ValidationError, match="session_secret"):
        Settings(env="production", session_secret="short-secret-under-32-chars")  # type: ignore[arg-type]

    # Production with strong >= 32 char secret succeeds
    strong_secret = "prod-strong-session-secret-0123456789abcdef"
    prod_cfg = Settings(
        env="production",
        session_secret=strong_secret,  # type: ignore[arg-type]
        admin_password_hash="  $argon2id$fallback-hash  ",
    )
    assert prod_cfg.get_session_secret() == strong_secret
    assert prod_cfg.get_admin_password_hash() == "$argon2id$fallback-hash"

    # Systemd LoadCredentialEncrypted takes precedence over env/config field
    cred_dir = tmp_path / "creds"
    cred_dir.mkdir()
    (cred_dir / "admin_password_hash").write_text("$argon2id$systemd-cred-hash\n", encoding="utf-8")
    (cred_dir / "session_secret").write_text(strong_secret + "-cred\n", encoding="utf-8")
    monkeypatch.setenv("CREDENTIALS_DIRECTORY", str(cred_dir))

    cred_cfg = Settings(env="production", admin_password_hash="$argon2id$fallback-hash")
    assert cred_cfg.get_admin_password_hash() == "$argon2id$systemd-cred-hash"
    assert cred_cfg.get_session_secret() == strong_secret + "-cred"


@pytest.mark.parametrize(
    "bad_id",
    ["../etc/passwd", "/" + "tmp/evil", "a/b", "a..b", "bad id", ""],
)
def test_domain_ids_reject_path_traversal(bad_id: str) -> None:
    with pytest.raises(ValidationError):
        ProjectMeta(id=bad_id, title="Demo")
    with pytest.raises(ValidationError):
        BrandKitSpec(id=bad_id, name="Channel")
    with pytest.raises(ValidationError):
        AdCampaignSpec(id=bad_id, name="Promo", sponsor_name="Acme")
    with pytest.raises(ValidationError):
        OverlayLayerSpec(id=bad_id, layer_type=OverlayLayerType.WATERMARK)


def test_ad_campaign_naive_datetime_utc_normalization_and_order() -> None:
    naive_start = datetime(2026, 6, 1, 10, 0, 0)
    naive_end = datetime(2026, 6, 1, 12, 0, 0)
    campaign = AdCampaignSpec(
        id="camp_01",
        name="Summer",
        sponsor_name="Acme",
        starts_at=naive_start,
        ends_at=naive_end,
    )
    assert campaign.starts_at is not None and campaign.starts_at.tzinfo == UTC
    assert campaign.ends_at is not None and campaign.ends_at.tzinfo == UTC
    assert campaign.is_active_at(datetime(2026, 6, 1, 11, 0, 0, tzinfo=UTC)) is True
    assert campaign.is_active_at(datetime(2026, 6, 1, 11, 0, 0)) is True
    assert campaign.is_active_at(datetime(2026, 6, 1, 13, 0, 0, tzinfo=UTC)) is False

    # ends_at <= starts_at rejected
    with pytest.raises(ValidationError, match="ends_at"):
        AdCampaignSpec(
            id="camp_02",
            name="Bad Window",
            sponsor_name="Acme",
            starts_at=naive_end,
            ends_at=naive_start,
        )
    with pytest.raises(ValidationError, match="ends_at"):
        AdCampaignSpec(
            id="camp_03",
            name="Zero Window",
            sponsor_name="Acme",
            starts_at=naive_start,
            ends_at=naive_start,
        )


def test_session_token_server_side_revocation_and_pruning() -> None:
    clear_revoked_tokens()
    try:
        signing_key = "revocation-test-signing-key-32bytes!"
        tok_a = sign_session_token("admin", signing_key, ttl_seconds=120)
        tok_b = sign_session_token("admin", signing_key, ttl_seconds=120)

        assert is_token_revoked(tok_a) is False
        assert verify_session_token(tok_a, signing_key) == "admin"

        revoke_session_token(tok_a)
        assert is_token_revoked(tok_a) is True
        assert verify_session_token(tok_a, signing_key) is None

        # Other session tokens remain valid
        assert is_token_revoked(tok_b) is False
        assert verify_session_token(tok_b, signing_key) == "admin"

        # Already-expired tokens are not kept in the revocation table
        expired_tok = sign_session_token("admin", signing_key, ttl_seconds=-5)
        revoke_session_token(expired_tok)
        assert is_token_revoked(expired_tok) is False
    finally:
        clear_revoked_tokens()


def test_redact_value_traceback_child_logger_and_audit_log(tmp_path: Path) -> None:
    clear_runtime_secrets()
    fake_sk = "sk_" + "live_" + "supersecret999"
    fake_runtime = "runtime_secret_value_abc123"
    register_runtime_secret(fake_runtime)
    try:
        # 1. redact_value recursively redacts dicts/lists/tuples
        nested = {
            "header": f"Authorization: Bearer {fake_runtime}",
            "items": [fake_sk, ("xi-api-key=leak_val_77", 42, True)],
            "count": 3,
        }
        cleaned = redact_value(nested)
        assert fake_runtime not in cleaned["header"]
        assert fake_sk not in cleaned["items"][0]
        assert "leak_val_77" not in cleaned["items"][1][0]
        assert cleaned["items"][1][1] == 42
        assert cleaned["count"] == 3

        # 2. SecretRedactingFilter formats and scrubs record.exc_info tracebacks
        flt = SecretRedactingFilter()
        try:
            raise RuntimeError(f"upstream rejected key {fake_sk} and {fake_runtime}")
        except RuntimeError:
            exc_info = sys.exc_info()

        rec = logging.LogRecord(
            name="persiancraft.core.test",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="request failed",
            args=(),
            exc_info=exc_info,
        )
        assert flt.filter(rec) is True
        assert rec.exc_info is None
        assert rec.exc_text is not None
        assert fake_sk not in rec.exc_text
        assert fake_runtime not in rec.exc_text
        assert "[REDACTED]" in rec.exc_text

        # 3. build_container attaches SecretRedactingFilter to root/package handlers so child
        #    loggers (persiancraft.core.*) are ALWAYS redacted!
        captured: list[str] = []

        class _ListHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                captured.append(self.format(record))

        handler = _ListHandler()
        root_logger = logging.getLogger()
        root_logger.addHandler(handler)
        try:
            settings = Settings(
                base_dir=tmp_path,
                data_dir=tmp_path / "data",
                assets_dir=tmp_path / "assets",
                backups_dir=tmp_path / "backups",
                env="test",
            )
            build_container(settings)

            child_logger = logging.getLogger("persiancraft.core.child_probe")
            child_logger.setLevel(logging.INFO)
            try:
                raise ValueError(f"child boom with {fake_sk}")
            except ValueError:
                child_logger.exception("child failure Bearer %s", fake_runtime)

            assert captured, "Expected child logger record to reach root handler"
            joined = "\n".join(captured)
            assert fake_sk not in joined
            assert fake_runtime not in joined
            assert "[REDACTED]" in joined
        finally:
            root_logger.removeHandler(handler)

        # 4. Database.append_audit_log redacts secrets before writing to SQLite
        db = Database(tmp_path / "audit.db")
        row = db.append_audit_log(
            "admin",
            "update_config",
            target="voice",
            detail={
                "headers": {"xi-api-key": "raw_leak_key_123"},
                "notes": [f"used {fake_sk}", f"token={fake_runtime}"],
                "ts": datetime.now(UTC).isoformat(),
                "window_end": (datetime.now(UTC) + timedelta(minutes=5)).isoformat(),
            },
        )
        stored_json = row["detail_json"]
        assert stored_json is not None
        assert "raw_leak_key_123" not in stored_json
        assert fake_sk not in stored_json
        assert fake_runtime not in stored_json
        parsed = json.loads(stored_json)
        assert parsed["notes"][0] == "used [REDACTED]"
    finally:
        clear_runtime_secrets()
