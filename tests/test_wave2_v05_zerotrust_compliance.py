"""Wave 2 / Phase 4 (v0.5) verification suite:
Dual-Unit Zero-Trust systemd, DNS-Pinned SSRF, UTS #55, FFmpeg Whitelist,
2026 Compliance, Paired SQLite Migrations, and Deep Readiness Probe.
"""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from persiancraft.api.app import create_app
from persiancraft.api.routers import health as health_router
from persiancraft.core.db import Database, discover_paired_migrations
from persiancraft.core.domain import (
    BeatSpec,
    CompositionGraphV1,
    DisclosureProfile,
    ProjectMeta,
    ProjectSpecV1,
    RectPx,
    VoiceProvenance,
)
from persiancraft.core.governor import ResourceSnapshot
from persiancraft.core.persian import ZWNJ
from persiancraft.core.security import (
    LINE_BREAK_SPOOF_CODEPOINTS,
    SecurityViolationError,
    reject_line_break_spoofing,
    resolve_and_pin_external_url,
    ssrf_safe_fetch,
)
from persiancraft.core.settings import Settings
from persiancraft.providers.export.adapters import MultiPlatformExportProvider
from persiancraft.providers.render.cdp_ffmpeg import Chrome158CdpFfmpegBackend
from persiancraft.providers.render.ffmpeg_spec import (
    build_chrome_sandbox_flags,
    infer_audio_demuxer,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = REPO_ROOT / "deploy"
MIGRATIONS_DIR = REPO_ROOT / "migrations"


def _parse_systemd_service_section(unit_path: Path) -> dict[str, list[str]]:
    """Parse key=value directives under [Service] preserving multi-value keys."""
    directives: dict[str, list[str]] = {}
    in_service = False
    for raw_line in unit_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            in_service = line == "[Service]"
            continue
        if in_service and "=" in line:
            key, val = line.split("=", 1)
            directives.setdefault(key.strip(), []).append(val.strip())
    return directives


# ----------------------------------------------------------------------
# 1. Dual-Unit Zero-Trust systemd Deployment
# ----------------------------------------------------------------------
def test_dual_unit_systemd_hardening_invariants() -> None:
    legacy_unit = REPO_ROOT / "docs" / "legacy" / "persiancraft.service"
    api_unit = DEPLOY_DIR / "persiancraft-api.service"
    render_unit = DEPLOY_DIR / "persiancraft-render@.service"

    assert not legacy_unit.exists()
    assert not (DEPLOY_DIR / "persiancraft.service").exists()
    assert not (DEPLOY_DIR / "persiancraft-render.service").exists()
    assert api_unit.is_file()
    assert render_unit.is_file()

    api = _parse_systemd_service_section(api_unit)
    assert "DynamicUser" not in api
    assert api["User"] == ["persiancraft-api"]
    assert api["Group"] == ["persiancraft-ipc"]
    assert api["StateDirectory"] == ["persiancraft"]
    assert api["LogsDirectory"] == ["persiancraft"]
    assert api["RestrictNamespaces"] == ["yes"]
    assert api["NoNewPrivileges"] == ["yes"]
    assert api["PrivateDevices"] == ["yes"]
    assert api["ProtectSystem"] == ["strict"]
    assert api["CapabilityBoundingSet"] == [""]
    assert api["AmbientCapabilities"] == [""]
    assert api["PrivateTmp"] == ["yes"]
    assert api["RestrictAddressFamilies"] == ["AF_UNIX AF_INET AF_INET6"]
    assert "@system-service" in api["SystemCallFilter"]

    creds = api.get("LoadCredentialEncrypted", [])
    cred_names = {entry.split(":", 1)[0] for entry in creds}
    assert {"elevenlabs_api_key", "session_secret", "admin_password_hash"}.issubset(cred_names)

    inaccessible = " ".join(api.get("InaccessiblePaths", []))
    for forbidden_path in (
        "-/opt/persiancraft/.env",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
        "/usr/bin/google-chrome",
        "/usr/bin/ffmpeg",
    ):
        assert forbidden_path in inaccessible

    render_text = render_unit.read_text(encoding="utf-8")
    render = _parse_systemd_service_section(render_unit)
    # ZERO secrets or credential directives of any kind in render unit
    assert "LoadCredentialEncrypted" not in render
    assert "LoadCredential" not in render
    assert "EnvironmentFile" not in render
    for secret_token in (
        "LoadCredentialEncrypted",
        "EnvironmentFile",
        "elevenlabs_api_key",
        "session_secret",
        "admin_password_hash",
        "--no-sandbox",
    ):
        assert secret_token not in render_text

    assert "DynamicUser" not in render
    assert render["User"] == ["persiancraft-render"]
    assert render["Group"] == ["persiancraft-ipc"]
    assert render["Type"] == ["oneshot"]
    assert "WantedBy=multi-user.target" not in render_text
    assert render["PrivateNetwork"] == ["yes"]
    assert render["RestrictNamespaces"] == ["user pid ipc net mnt"]
    assert "PERSIANCRAFT_CHROME_NO_SANDBOX=0" in render.get("Environment", [])
    assert render["ProtectSystem"] == ["strict"]
    assert render["PrivateTmp"] == ["yes"]
    assert render["PrivateDevices"] == ["yes"]
    assert render["CapabilityBoundingSet"] == [""]
    assert render["AmbientCapabilities"] == [""]
    assert "PERSIANCRAFT_RUNTIME_PROFILE=4gb_safe" in render.get("Environment", [])
    assert render["MemoryHigh"] == ["1.9G"]
    assert render["MemoryMax"] == ["2.3G"]
    assert render["TimeoutStartSec"] == ["900s"]
    assert render["TasksMax"] == ["256"]
    assert render["RestrictAddressFamilies"] == ["AF_UNIX AF_INET AF_INET6 AF_NETLINK"]
    assert "chroot pivot_root unshare setns mount umount2" in render["SystemCallFilter"]
    assert render["OOMPolicy"] == ["stop"]


# ----------------------------------------------------------------------
# 2. DNS-Pinned SSRF Fetch & Unicode UTS #55 Guard
# ----------------------------------------------------------------------
def test_uts55_line_break_and_bidi_spoofing_guard() -> None:
    assert frozenset({0x0085, 0x2028, 0x2029}) == LINE_BREAK_SPOOF_CODEPOINTS

    legit_persian = (
        f"سلام می{ZWNJ}خواهم درباره\u200dی متن\u00a0فارسی\nخط دوم\r\nخط سوم صحبت کنم."
    )
    assert reject_line_break_spoofing(legit_persian) == legit_persian

    for spoof_ch in ("\u0085", "\u2028", "\u2029"):
        bad = f"سلام {spoof_ch} دنیا"
        with pytest.raises(SecurityViolationError):
            reject_line_break_spoofing(bad)
        with pytest.raises(SecurityViolationError):
            reject_line_break_spoofing(bad, block_bidi_overrides=False)

    bidi_payload = "سلام \u202eتست\u202c دنیا"
    with pytest.raises(SecurityViolationError):
        reject_line_break_spoofing(bidi_payload)
    assert reject_line_break_spoofing(bidi_payload, block_bidi_overrides=False) == bidi_payload


@pytest.mark.asyncio
async def test_ssrf_safe_fetch_dns_pinning_ipv4_ipv6_rebinding_redirects_and_size_cap() -> None:
    # 1. IPv4 DNS pinning, Host header, SNI extension, single-shot resolution (no rebinding TOCTOU)
    captured_requests: list[httpx.Request] = []
    resolve_calls = 0

    def _ipv4_rebind_attempt(_host: str) -> list[str]:
        nonlocal resolve_calls
        resolve_calls += 1
        # If resolver were ever called twice, second call would return internal IP!
        return ["93.184.216.34"] if resolve_calls == 1 else ["127.0.0.1"]

    def _ok_handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(200, headers={"content-type": "text/plain"}, content=b"hello-world")

    # Default allowed_ports={443} blocks port 8443
    with pytest.raises(SecurityViolationError, match="Port 8443"):
        await ssrf_safe_fetch(
            "https://api.example.com:8443/v1/data?x=1#ignored-frag",
            resolver=lambda _h: ["93.184.216.34"],
            transport=httpx.MockTransport(_ok_handler),
        )

    res = await ssrf_safe_fetch(
        "https://api.example.com:8443/v1/data?x=1#ignored-frag",
        headers={"X-Custom": "1", "Host": "spoofed.internal"},
        resolver=_ipv4_rebind_attempt,
        transport=httpx.MockTransport(_ok_handler),
        allowed_ports=frozenset({443, 8443}),
    )
    assert resolve_calls == 1
    assert res["status_code"] == 200
    assert res["content"] == b"hello-world"
    assert res["pinned_ip"] == "93.184.216.34"
    assert res["original_host"] == "api.example.com"
    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert str(req.url) == "https://93.184.216.34:8443/v1/data?x=1"
    assert req.headers["host"] == "api.example.com:8443"
    assert req.headers["x-custom"] == "1"
    assert req.extensions.get("sni_hostname") == "api.example.com"

    # 2. Global IPv6 pinning formats bracketed [ipv6]
    pinned_v6 = resolve_and_pin_external_url(
        "https://cdn.example.com/clip.png?v=2#frag",
        resolver=lambda _h: ["2606:2800:220:1:248:1893:25c8:1946"],
    )
    assert pinned_v6["pinned_ip"] == "[2606:2800:220:1:248:1893:25c8:1946]"
    assert pinned_v6["pinned_url"] == "https://[2606:2800:220:1:248:1893:25c8:1946]/clip.png?v=2"
    assert pinned_v6["host_header"] == "cdn.example.com"
    assert pinned_v6["sni_hostname"] == "cdn.example.com"

    # Non-global IPv6 documentation prefix (2001:db8::1) remains blocked
    with pytest.raises(SecurityViolationError):
        resolve_and_pin_external_url(
            "https://docv6.example.com/",
            resolver=lambda _h: ["2001:db8::1"],
        )

    # 3. Private-IP / mixed DNS rebinding blocked before any network I/O
    with pytest.raises(SecurityViolationError):
        await ssrf_safe_fetch(
            "https://dual.example.com/secret",
            resolver=lambda _h: ["93.184.216.34", "10.0.0.1"],
            transport=httpx.MockTransport(_ok_handler),
        )

    # 4. 3xx redirect blocked (prevents redirect-to-metadata SSRF)
    def _redirect_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            302,
            headers={"Location": "https://169.254.169.254/latest/meta-data/"},
        )

    with pytest.raises(SecurityViolationError, match="redirect"):
        await ssrf_safe_fetch(
            "https://redir.example.com/start",
            resolver=lambda _h: ["93.184.216.34"],
            transport=httpx.MockTransport(_redirect_handler),
        )

    # 5. Streaming max_bytes overflow blocked
    class _ChunkedStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> Any:
            yield b"A" * 64
            yield b"B" * 64

    def _oversize_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_ChunkedStream())

    with pytest.raises(SecurityViolationError, match="max_bytes"):
        await ssrf_safe_fetch(
            "https://big.example.com/blob",
            max_bytes=100,
            resolver=lambda _h: ["93.184.216.34"],
            transport=httpx.MockTransport(_oversize_handler),
        )


# ----------------------------------------------------------------------
# 3. FFmpeg -protocol_whitelist file,pipe & Explicit Audio Demuxers
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    ("filename", "expected_demuxer"),
    [
        ("master.wav", "wav"),
        ("VOICE.WAV", "wav"),
        ("track.mp3", "mp3"),
        ("narration.ogg", "ogg"),
        ("narration.opus", "ogg"),
        ("clip.aac", "aac"),
        ("studio.flac", "flac"),
        ("mix.m4a", "mov,mp4,m4a,3gp,3g2,mj2"),
        ("mix.mp4", "mov,mp4,m4a,3gp,3g2,mj2"),
        ("web.webm", "matroska,webm"),
        ("web.mkv", "matroska,webm"),
        ("unknown.xyz", None),
    ],
)
def test_infer_audio_demuxer_mappings(filename: str, expected_demuxer: str | None) -> None:
    assert infer_audio_demuxer(Path(filename)) == expected_demuxer


def test_cdp_ffmpeg_protocol_whitelist_explicit_demuxer_and_no_disable_sandbox(
    tmp_path: Path,
) -> None:
    backend = Chrome158CdpFfmpegBackend()
    graph = CompositionGraphV1(
        project_id="v05-render",
        width=1080,
        height=1920,
        fps=60,
        total_duration_ms=5000,
        safe_zone_profile="universal",
        safe_area=RectPx(x=60, y=250, width=840, height=1120),
    )

    args = backend.build_ffmpeg_args(graph, Path("master.flac"), Path("out.mp4"))
    # Protocol whitelist appears before BOTH pipe:0 and audio input
    pw_indices = [i for i, tok in enumerate(args) if tok == "-protocol_whitelist"]
    assert len(pw_indices) == 2
    assert all(args[i + 1] == "file,pipe" for i in pw_indices)

    first_i = args.index("-i")
    second_i = args.index("-i", first_i + 1)
    assert pw_indices[0] < first_i
    assert first_i < pw_indices[1] < second_i
    # Explicit audio demuxer emitted immediately before audio -i
    assert args[second_i - 2 : second_i] == ["-f", "flac"]
    assert args[second_i + 1] == "master.flac"
    assert "-use_editlist" not in args

    # Hook A/B splice args place -protocol_whitelist file,pipe before -f concat
    splice = backend.build_hook_ab_splice_args(
        Path("hook.mp4"), Path("body.mp4"), Path("out_ab.mp4")
    )
    pw_splice = splice.index("-protocol_whitelist")
    f_concat = splice.index("-f")
    assert splice[pw_splice + 1] == "file,pipe"
    assert pw_splice < f_concat
    assert splice[f_concat + 1] == "concat"

    # Chrome sandbox flags NEVER emit --no-sandbox
    chrome_flags = build_chrome_sandbox_flags(render_port=18900)
    assert "--no-sandbox" not in chrome_flags

    # Live FFmpeg sanity check: confirm real ffmpeg accepts -protocol_whitelist file,pipe + -f wav
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        wav_path = tmp_path / "silence.wav"
        gen = subprocess.run(  # noqa: S603
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-t",
                "0.2",
                "-i",
                "anullsrc=channel_layout=stereo:sample_rate=48000",
                str(wav_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert gen.returncode == 0, gen.stderr
        probe = subprocess.run(  # noqa: S603
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-protocol_whitelist",
                "file,pipe",
                "-f",
                "wav",
                "-i",
                str(wav_path),
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert probe.returncode == 0, probe.stderr


# ----------------------------------------------------------------------
# 4. 2026 Compliance (YouTube API v3 status patch, C2PA opt-in, EU Art. 50)
# ----------------------------------------------------------------------
def test_2026_compliance_disclosure_profile_and_export_manifest() -> None:
    exporter = MultiPlatformExportProvider()
    graph = CompositionGraphV1(
        project_id="comp_proj",
        total_duration_ms=12000,
        safe_zone_profile="universal",
        safe_area=RectPx(x=60, y=250, width=840, height=1120),
    )

    # Case A: Own clone, non-realistic visuals, default C2PA opt-out, EU Art. 50 enabled
    spec_clone = ProjectSpecV1(
        project_meta=ProjectMeta(id="comp_proj", title="تحلیل هوش مصنوعی", lang="fa"),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="نکته مهم امروز",
                tts_text="نکته مهم امروز",
            )
        ],
        disclosure=DisclosureProfile(
            voice_provenance=VoiceProvenance.OWN_CLONE,
            realistic_synthetic_visuals=False,
            has_paid_product_placement=False,
            eu_ai_act_art50_enabled=True,
        ),
    )
    manifest_a = exporter.build_export_manifest(spec_clone, graph)
    yt_a = manifest_a["youtube_shorts"]
    assert yt_a["api_v3_status_patch"] == {
        "privacyStatus": "private",
        "containsSyntheticMedia": False,
    }
    assert yt_a["api_v3_paid_placement_details"] == {
        "hasPaidProductPlacement": False,
    }
    assert yt_a["contains_synthetic_media_write_only"] is True
    assert yt_a["persist_disclosure_in_sqlite_required"] is True
    assert yt_a["youtube_synthetic_media_submitted"] is False

    c2pa_a = manifest_a["c2pa_policy"]
    assert c2pa_a["inject_c2pa"] is False
    assert c2pa_a["exempt_from_mandatory_c2pa"] is True
    assert "irreversible" in c2pa_a["irreversible_studio_warning"].lower()

    eu_a = manifest_a["eu_ai_act_art50"]
    assert eu_a["enabled"] is True
    assert eu_a["enforceable_since"] == "2026-08-02"
    assert eu_a["requires_disclosure_marker"] is True
    assert eu_a["preserve_audio_provenance_watermark"] is True
    assert len(eu_a["compliance_checklist"]) >= 2

    # Case B: Stock AI + explicit C2PA opt-in + submitted flag
    spec_stock = ProjectSpecV1(
        project_meta=ProjectMeta(id="comp_proj_2", title="AI Demo", lang="en"),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="Synthetic voice demo",
                tts_text="Synthetic voice demo",
            )
        ],
        disclosure=DisclosureProfile(
            voice_provenance=VoiceProvenance.STOCK_AI,
            realistic_synthetic_visuals=True,
            has_paid_product_placement=True,
            c2pa_explicit_opt_in=True,
            youtube_synthetic_media_submitted=True,
        ),
    )
    manifest_b = exporter.build_export_manifest(spec_stock, graph)
    assert manifest_b["youtube_shorts"]["api_v3_status_patch"] == {
        "privacyStatus": "private",
        "containsSyntheticMedia": True,
    }
    assert manifest_b["youtube_shorts"]["api_v3_paid_placement_details"] == {
        "hasPaidProductPlacement": True,
    }
    assert manifest_b["youtube_shorts"]["youtube_synthetic_media_submitted"] is True
    assert manifest_b["c2pa_policy"]["inject_c2pa"] is True
    assert manifest_b["c2pa_policy"]["exempt_from_mandatory_c2pa"] is False
    assert manifest_b["eu_ai_act_art50"]["enabled"] is False
    assert manifest_b["eu_ai_act_art50"]["requires_disclosure_marker"] is False
    assert manifest_b["eu_ai_act_art50"]["compliance_checklist"] == []


# ----------------------------------------------------------------------
# 5. Paired Reversible SQLite Migrations & Disclosure Persistence
# ----------------------------------------------------------------------
def test_paired_migrations_rollback_reapply_and_disclosure_records(tmp_path: Path) -> None:
    discovered = discover_paired_migrations(MIGRATIONS_DIR)
    assert any(m["version"] == 2 and m["name"] == "disclosure_records" for m in discovered)
    assert any(m["version"] == 3 and m["name"] == "ledger_and_job_indexes" for m in discovered)

    # Missing .undo.sql MUST fail validation
    bad_dir = tmp_path / "bad_migrations"
    bad_dir.mkdir()
    (bad_dir / "0003_orphan.up.sql").write_text("CREATE TABLE t(id INT);", encoding="utf-8")
    with pytest.raises(ValueError, match="undo.sql"):
        discover_paired_migrations(bad_dir)

    # Initialize DB at schema version 3
    db = Database(tmp_path / "data" / "persiancraft.db")
    assert db.get_schema_version() == 3

    conn = db.connect()
    try:
        assert int(conn.execute("PRAGMA user_version;").fetchone()[0]) == 3
    finally:
        conn.close()

    # Disclosure record upsert + get + update
    rec = db.upsert_disclosure_record(
        "proj_yt_01",
        youtube_contains_synthetic_media=True,
        c2pa_applied=False,
        eu_ai_act_art50=True,
        external_video_id="dQw4w9WgXcQ",
        submitted_at="2026-08-03T12:00:00+00:00",
    )
    assert rec["project_id"] == "proj_yt_01"
    assert rec["youtube_contains_synthetic_media"] == 1
    assert rec["c2pa_applied"] == 0
    assert rec["eu_ai_act_art50"] == 1
    assert rec["external_video_id"] == "dQw4w9WgXcQ"

    fetched = db.get_disclosure_record("proj_yt_01")
    assert fetched is not None
    assert fetched["submitted_at"] == "2026-08-03T12:00:00+00:00"
    assert db.get_disclosure_record("does_not_exist") is None

    updated = db.upsert_disclosure_record(
        "proj_yt_01",
        youtube_contains_synthetic_media=True,
        c2pa_applied=True,
        eu_ai_act_art50=True,
        external_video_id="dQw4w9WgXcQ",
    )
    assert updated["c2pa_applied"] == 1

    # Rollback migration 0003 -> drops 0003 indexes and sets PRAGMA user_version = 2
    rb3 = db.rollback_paired_migration(3, MIGRATIONS_DIR)
    assert rb3["rolled_back"] is True
    assert rb3["user_version"] == 2
    assert db.get_schema_version() == 2

    # Rollback migration 0002 -> drops disclosure_records and sets PRAGMA user_version = 1
    rb = db.rollback_paired_migration(2, MIGRATIONS_DIR)
    assert rb["rolled_back"] is True
    assert rb["user_version"] == 1
    assert db.get_schema_version() == 1
    conn = db.connect()
    try:
        assert int(conn.execute("PRAGMA user_version;").fetchone()[0]) == 1
        tbl = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='disclosure_records'"
        ).fetchone()
        assert tbl is None
    finally:
        conn.close()

    # Re-apply migration 0002 -> recreates disclosure_records and sets PRAGMA user_version = 2
    ap = db.apply_paired_migration(2, MIGRATIONS_DIR)
    assert ap["applied"] is True
    assert ap["user_version"] == 2
    assert db.get_schema_version() == 2
    conn = db.connect()
    try:
        assert int(conn.execute("PRAGMA user_version;").fetchone()[0]) == 2
        tbl = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='disclosure_records'"
        ).fetchone()
        assert tbl is not None
    finally:
        conn.close()

    # Re-apply migration 0003 -> restores all 5 indexes and sets PRAGMA user_version = 3
    ap3 = db.apply_paired_migration(3, MIGRATIONS_DIR)
    assert ap3["applied"] is True
    assert ap3["user_version"] == 3
    assert db.get_schema_version() == 3


# ----------------------------------------------------------------------
# 6. Deep Readiness Probe (/api/v1/health/ready)
# ----------------------------------------------------------------------
def test_deep_readiness_probe_healthy_and_all_failure_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        env="test",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        auth_disabled_in_tests=True,
        min_free_disk_gib=0.01,
        min_free_ram_mib=1,
    )
    app = create_app(settings)

    with TestClient(app) as client:
        container = app.state.container
        # Ensure deterministic binary check even if host lacks one
        container.binary_locator = lambda name: f"/usr/bin/{name}"

        # Liveness remains unchanged
        live = client.get("/api/v1/health")
        assert live.status_code == 200
        assert live.json()["status"] == "ok"
        assert live.json()["schema_version"] == 3

        # 1. Healthy readiness -> 200
        ready = client.get("/api/v1/health/ready")
        assert ready.status_code == 200
        body = ready.json()
        assert body["status"] == "ready"
        assert body["checks"]["sqlite_wal_write"]["ok"] is True
        assert body["checks"]["sqlite_wal_write"]["journal_mode"] == "wal"
        assert body["checks"]["binaries"]["ok"] is True
        assert body["checks"]["disk_space"]["ok"] is True
        # Probe rolled back cleanly (no junk flag persisted)
        assert container.db.get_flag("_readiness_probe") is None

        # 2. Missing binary (ffmpeg) -> 503
        container.binary_locator = lambda name: None if name == "ffmpeg" else f"/usr/bin/{name}"
        missing_bin = client.get("/api/v1/health/ready")
        assert missing_bin.status_code == 503
        mb_body = missing_bin.json()
        assert mb_body["status"] == "not_ready"
        assert mb_body["checks"]["binaries"]["ok"] is False
        assert mb_body["checks"]["binaries"]["ffmpeg"] is False
        assert "ffmpeg" in mb_body["checks"]["binaries"]["missing"]

        # Restore binaries, fail disk threshold -> 503
        container.binary_locator = lambda name: f"/usr/bin/{name}"
        low_disk_snap = ResourceSnapshot(
            total_ram_mib=4096.0,
            free_ram_mib=2048.0,
            free_ram_gib=2.0,
            total_disk_gib=20.0,
            free_disk_gib=0.001,
            probed_path=str(tmp_path),
            captured_at=datetime.now(UTC).isoformat(),
        )
        monkeypatch.setattr(health_router, "probe_resources", lambda _p: low_disk_snap)
        low_disk = client.get("/api/v1/health/ready")
        assert low_disk.status_code == 503
        ld_body = low_disk.json()
        assert ld_body["status"] == "not_ready"
        assert ld_body["checks"]["disk_space"]["ok"] is False

        # Restore healthy disk, verify read-only SQLite probe succeeds without write lock
        # and fails cleanly (503) when SQLite is unreachable
        ok_disk_snap = ResourceSnapshot(
            total_ram_mib=4096.0,
            free_ram_mib=2048.0,
            free_ram_gib=2.0,
            total_disk_gib=20.0,
            free_disk_gib=10.0,
            probed_path=str(tmp_path),
            captured_at=datetime.now(UTC).isoformat(),
        )
        monkeypatch.setattr(health_router, "probe_resources", lambda _p: ok_disk_snap)

        def _broken_connect() -> sqlite3.Connection:
            raise sqlite3.OperationalError("database unavailable")

        monkeypatch.setattr(container.db, "connect", _broken_connect)
        ro_resp = client.get("/api/v1/health/ready")
        assert ro_resp.status_code == 503
        ro_body = ro_resp.json()
        assert ro_body["status"] == "not_ready"
        assert ro_body["checks"]["sqlite_wal_write"]["ok"] is False
        assert ro_body["checks"]["sqlite_wal_write"]["readable"] is False
        assert ro_body["checks"]["sqlite_wal_write"]["read_only_probe"] is True


@pytest.mark.asyncio
async def test_pr6_coderabbit_review_regressions(tmp_path: Path) -> None:
    import gzip
    import json as json_mod

    # 1. Dual-unit systemd: cutover note, SPLIT_RENDER_WORKER, PERSIANCRAFT_ASSETS_ROOT
    api_text = (DEPLOY_DIR / "persiancraft-api.service").read_text(encoding="utf-8")
    assert "rsync -a /opt/persiancraft/data" in api_text
    assert "PERSIANCRAFT_SPLIT_RENDER_WORKER=true" in api_text

    render_text = (DEPLOY_DIR / "persiancraft-render@.service").read_text(encoding="utf-8")
    assert "PERSIANCRAFT_ASSETS_ROOT=/var/lib/persiancraft/assets" in render_text
    assert "PERSIANCRAFT_ASSETS_DIR=" not in render_text

    # 2. /health/ready succeeds (200) when split_render_worker=True even if ffmpeg/node absent
    split_settings = Settings(
        env="test",
        auth_disabled_in_tests=True,
        data_dir=tmp_path / "split_data",
        assets_dir=tmp_path / "split_assets",
        backups_dir=tmp_path / "split_backups",
        min_free_disk_gib=0.001,
        split_render_worker=True,
    )
    app = create_app(split_settings)
    with TestClient(app) as client:
        app.state.container.binary_locator = lambda _name: None
        r = client.get("/api/v1/health/ready")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ready"
        assert body["checks"]["binaries"]["ok"] is True
        assert body["checks"]["binaries"]["mode"] == "delegated_to_render_worker"

    # 3. IDNA hostname encoding in Host header + SNI for Unicode domains
    idna_pinned = resolve_and_pin_external_url(
        "https://bücher.de/audio.mp3",
        resolver=lambda _h: ["93.184.216.34"],
    )
    assert idna_pinned["host_header"] == "xn--bcher-kva.de"
    assert idna_pinned["sni_hostname"] == "xn--bcher-kva.de"

    # 4. ssrf_safe_fetch forces Accept-Encoding: identity and rejects gzip bombs before inflating
    captured_ae: list[str] = []

    def _gzip_handler(request: httpx.Request) -> httpx.Response:
        captured_ae.append(request.headers.get("accept-encoding", ""))
        bomb = gzip.compress(b"A" * (128 * 1024))
        return httpx.Response(
            200,
            content=bomb,
            headers={"content-encoding": "gzip", "content-type": "application/octet-stream"},
        )

    with pytest.raises(SecurityViolationError, match="Content-Encoding"):
        await ssrf_safe_fetch(
            "https://bücher.de/bomb.bin",
            max_bytes=1024,
            resolver=lambda _h: ["93.184.216.34"],
            transport=httpx.MockTransport(_gzip_handler),
        )
    assert captured_ae == ["identity"]

    # 5. EU AI Act Art. 50 rejects disabling audio provenance watermark preservation
    with pytest.raises(ValueError, match="preserve_audio_provenance_watermark"):
        DisclosureProfile(
            eu_ai_act_art50_enabled=True,
            preserve_audio_provenance_watermark=False,
        )

    # 6. Executable JS builder in renderer/engine/cdp_pipe.mjs applies whitelist + audio demuxer
    node_bin = shutil.which("node")
    if node_bin is not None:
        m4a_path = str(tmp_path / "master_audio.m4a")
        out_mp4 = str(tmp_path / "out.mp4")
        js_check = (
            "import { buildFfmpegArgs } from './renderer/engine/cdp_pipe.mjs';"
            f"const a = buildFfmpegArgs({{audioPath: {m4a_path!r}, outputPath: {out_mp4!r}}});"
            f"const b = buildFfmpegArgs({{audioPath: null, outputPath: {out_mp4!r}}});"
            "console.log(JSON.stringify({a, b}));"
        )
        proc = subprocess.run(  # noqa: S603
            [node_bin, "--input-type=module", "-e", js_check],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        parsed = json_mod.loads(proc.stdout)
        args_with_audio: list[str] = parsed["a"]
        assert "-protocol_whitelist" in args_with_audio
        assert args_with_audio[args_with_audio.index("-protocol_whitelist") + 1] == "file,pipe"
        m4a_idx = args_with_audio.index(m4a_path)
        assert args_with_audio[m4a_idx - 3 : m4a_idx] == [
            "-f",
            "mov,mp4,m4a,3gp,3g2,mj2",
            "-i",
        ]
        # Generated-silence branch preserved when audioPath is null
        args_silent: list[str] = parsed["b"]
        assert "lavfi" in args_silent
        assert any("anullsrc=" in tok for tok in args_silent)


def test_health_ready_uses_read_only_connect_and_does_not_create_missing_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inspect
    from urllib.parse import quote

    settings = Settings(
        env="test",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        auth_disabled_in_tests=True,
        min_free_disk_gib=0.01,
        min_free_ram_mib=1,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        container = app.state.container
        container.binary_locator = lambda name: f"/usr/bin/{name}"

        connect_calls: list[bool] = []
        opened_conns: list[sqlite3.Connection] = []
        orig_connect = container.db.connect
        db_supports_ro = "read_only" in inspect.signature(Database.connect).parameters

        def _spy_connect(*, read_only: bool = False) -> sqlite3.Connection:
            connect_calls.append(read_only)
            if read_only:
                if db_supports_ro:
                    conn = orig_connect(read_only=True)  # type: ignore[call-arg]
                else:
                    uri = f"file:{quote(str(container.db.db_path))}?mode=ro"
                    conn = sqlite3.connect(uri, uri=True, timeout=5.0, check_same_thread=False)
                opened_conns.append(conn)
                return conn
            return orig_connect()

        monkeypatch.setattr(container.db, "connect", _spy_connect)

        # 1. Healthy DB probe calls connect(read_only=True) and closes connection in finally
        r_ok = client.get("/api/v1/health/ready")
        assert r_ok.status_code == 200
        assert connect_calls == [True]
        assert len(opened_conns) == 1
        with pytest.raises(sqlite3.ProgrammingError):
            opened_conns[0].execute("SELECT 1;")

        # 2. Missing DB path returns 503 AND MUST NOT create a stray empty SQLite file on disk
        missing_dir = tmp_path / "missing_ro_probe"
        missing_dir.mkdir(parents=True, exist_ok=True)
        missing_db = missing_dir / "absent.db"
        assert not missing_db.exists()

        orig_db_path = container.db.db_path
        try:
            container.db.db_path = missing_db
            r_missing = client.get("/api/v1/health/ready")
            assert r_missing.status_code == 503
            assert r_missing.json()["status"] == "not_ready"
            assert r_missing.json()["checks"]["sqlite_wal_write"]["ok"] is False
            assert connect_calls == [True, True]
            assert not missing_db.exists()

            # When Database.connect natively supports read_only=True, also test unpatched path
            if db_supports_ro:
                monkeypatch.undo()
                missing_db_real = missing_dir / "absent_real.db"
                container.db.db_path = missing_db_real
                r_real_missing = client.get("/api/v1/health/ready")
                assert r_real_missing.status_code == 503
                assert not missing_db_real.exists()
        finally:
            container.db.db_path = orig_db_path
