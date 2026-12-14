"""Sprint 1 v1.1 regression suite: P0 leaks, security, credit integrity & renderer teardown."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import shutil
import subprocess
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from persiancraft.api.app import create_app
from persiancraft.api.routers import health as health_router
from persiancraft.cli import _cmd_smoke_test_elevenlabs
from persiancraft.core.cas import (
    ContentAddressableStore,
    build_semantic_audio_blocks,
    compute_audio_cache_key,
)
from persiancraft.core.container import build_container
from persiancraft.core.db import Database
from persiancraft.core.domain import (
    AudioBlockSpec,
    AudioConfigSpec,
    BeatSpec,
    CompositionGraphV1,
    ProjectMeta,
    ProjectSpecV1,
    RectPx,
)
from persiancraft.core.ledger import CreditLedger, estimate_tts_credits
from persiancraft.core.security import (
    SecretRedactingFilter,
    SecurityViolationError,
    clear_revoked_tokens,
    clear_runtime_secrets,
    hash_password,
    is_token_revoked,
    redact_secrets,
    revoke_session_token,
    sanitize_script_text,
    set_revocation_store,
    sign_session_token,
    ssrf_safe_fetch,
    verify_session_token,
)
from persiancraft.core.settings import Settings
from persiancraft.pipeline.runner import (
    ModularPipelineRunner,
    PipelineExecutionError,
    PipelineRunOptions,
    _normalize_synthesis_output,
)
from persiancraft.providers.qa.adapters import DeterministicQaCritic
from persiancraft.providers.render.cdp_ffmpeg import Chrome158CdpFfmpegBackend
from persiancraft.providers.voice.elevenlabs_dubbing import ElevenLabsDubbingV2Client
from persiancraft.providers.voice.local_fallbacks import GeminiFlashTtsProvider

REPO_ROOT = Path(__file__).resolve().parents[1]
CDP_PIPE_MJS = REPO_ROOT / "renderer" / "engine" / "cdp_pipe.mjs"
NODE_BIN = shutil.which("node") or "/usr/bin/node"


def _make_settings(
    tmp_path: Path,
    *,
    env: Literal["development", "production", "test"] = "test",
    auth_disabled: bool = True,
    max_credits_per_job: int = 5000,
    daily_credit_cap: int = 50000,
) -> Settings:
    return Settings(
        env=env,
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        runtime_profile="6gb_studio",
        auth_disabled_in_tests=auth_disabled,
        admin_username="admin",
        admin_password_hash=hash_password("StrongPass!2026"),
        session_secret="sprint1-session-secret-0123456789abcdef",
        min_free_disk_gib=0.01,
        min_free_ram_mib=1,
        max_credits_per_job=max_credits_per_job,
        daily_credit_cap=daily_credit_cap,
    )


def _seed_project(
    container: Any,
    project_id: str = "proj_s1",
    *,
    asset_refs: list[str] | None = None,
) -> ProjectSpecV1:
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id=project_id, title="تست اسپرینت یک", lang="fa"),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="سلام دنیا این تست اول است.",
                tts_text="سلام دنیا این تست اول است.",
                asset_refs=asset_refs or [],
            ),
            BeatSpec(
                id="b1",
                index=1,
                is_hook=False,
                display_text="ادامه متن فارسی برای تست کش.",
                tts_text="ادامه متن فارسی برای تست کش.",
            ),
        ],
        audio_config=AudioConfigSpec(
            voice_provider="elevenlabs_rest",
            voice_id="voice_fa_01",
            model_id="eleven_v4_turbo",
        ),
    )
    container.db.upsert_project(
        project_id=spec.project_meta.id,
        title=spec.project_meta.title,
        status=spec.project_meta.status.value,
        spec_json=spec.model_dump_json(),
    )
    return spec


# ----------------------------------------------------------------------
# 1. Credit Telemetry, CAS Canonicalization, Ledger & Runner Guards
# ----------------------------------------------------------------------
def test_cas_persian_canonicalization_float_rounding_and_v3_clamping() -> None:
    spec_arabic = ProjectSpecV1(
        project_meta=ProjectMeta(id="p_ar", title="test", lang="fa"),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="كتاب فارسي",
                tts_text="كتاب   فارسي مي\u200c\u200cشود",
            )
        ],
        audio_config=AudioConfigSpec(voice_id="v1", model_id="eleven_v4_turbo"),
    )
    spec_persian = ProjectSpecV1(
        project_meta=ProjectMeta(id="p_fa", title="test", lang="fa"),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="کتاب فارسی",
                tts_text="کتاب فارسی می‌شود",
            )
        ],
        audio_config=AudioConfigSpec(voice_id="v1", model_id="eleven_v4_turbo"),
    )
    b_ar = build_semantic_audio_blocks(spec_arabic)[0]
    b_fa = build_semantic_audio_blocks(spec_persian)[0]
    assert b_ar.combined_tts_text == b_fa.combined_tts_text
    assert b_ar.cache_key == b_fa.cache_key

    # Float rounding + ignoring unused dialogue_mode & non-v4 clone_strength
    k_a = compute_audio_cache_key(
        text_norm="سلام",
        voice_id="v1",
        model_id="eleven_multilingual_v2",
        voice_settings={
            "stability": 0.4500001,
            "similarity_boost": 0.7800002,
            "clone_strength": 0.9,
            "dialogue_mode": True,
        },
        pronunciation_dict_ver="v1",
        output_format="flac",
        lang="fa",
        seed=42,
    )
    k_b = compute_audio_cache_key(
        text_norm="سلام",
        voice_id="v1",
        model_id="eleven_multilingual_v2",
        voice_settings={
            "stability": 0.45,
            "similarity_boost": 0.78,
            "clone_strength": 0.0,
            "dialogue_mode": False,
        },
        pronunciation_dict_ver="v1",
        output_format="flac",
        lang="fa",
        seed=42,
    )
    assert k_a == k_b

    # On eleven_v4*, effective clone_strength (> 0.0) differentiates cache keys & rounds to 4dp
    k_v4_zero = compute_audio_cache_key(
        text_norm="سلام",
        voice_id="v1",
        model_id="eleven_v4_turbo",
        voice_settings={
            "stability": 0.4500001,
            "similarity_boost": 0.7800002,
            "clone_strength": 0.0,
            "dialogue_mode": True,
        },
        pronunciation_dict_ver="v1",
        output_format="flac",
        lang="fa",
        seed=42,
    )
    k_v4_omitted = compute_audio_cache_key(
        text_norm="سلام",
        voice_id="v1",
        model_id="eleven_v4_turbo",
        voice_settings={
            "stability": 0.45,
            "similarity_boost": 0.78,
            "dialogue_mode": False,
        },
        pronunciation_dict_ver="v1",
        output_format="flac",
        lang="fa",
        seed=42,
    )
    k_v4_clone = compute_audio_cache_key(
        text_norm="سلام",
        voice_id="v1",
        model_id="eleven_v4_turbo",
        voice_settings={
            "stability": 0.45,
            "similarity_boost": 0.78,
            "clone_strength": 0.9,
        },
        pronunciation_dict_ver="v1",
        output_format="flac",
        lang="fa",
        seed=42,
    )
    assert k_v4_zero == k_v4_omitted
    assert k_v4_clone != k_v4_zero

    # eleven_v3 stability clamping to {0.0 (<=0.38), 0.5 (<0.60), 1.0 (>=0.60)}
    k_v3_low_a = compute_audio_cache_key(
        text_norm="سلام",
        voice_id="v1",
        model_id="eleven_v3",
        voice_settings={"stability": 0.35},
        pronunciation_dict_ver="v1",
        output_format="flac",
        lang="fa",
        seed=42,
    )
    k_v3_low_b = compute_audio_cache_key(
        text_norm="سلام",
        voice_id="v1",
        model_id="eleven_v3",
        voice_settings={"stability": 0.38},
        pronunciation_dict_ver="v1",
        output_format="flac",
        lang="fa",
        seed=42,
    )
    k_v3_mid = compute_audio_cache_key(
        text_norm="سلام",
        voice_id="v1",
        model_id="eleven_v3",
        voice_settings={"stability": 0.45},
        pronunciation_dict_ver="v1",
        output_format="flac",
        lang="fa",
        seed=42,
    )
    k_v3_high = compute_audio_cache_key(
        text_norm="سلام",
        voice_id="v1",
        model_id="eleven_v3",
        voice_settings={"stability": 0.65},
        pronunciation_dict_ver="v1",
        output_format="flac",
        lang="fa",
        seed=42,
    )
    assert k_v3_low_a == k_v3_low_b
    assert len({k_v3_low_a, k_v3_mid, k_v3_high}) == 3


def test_normalize_synthesis_output_reads_credits_spent_and_output_format() -> None:
    audio_b, align, credits, ext, meta = _normalize_synthesis_output(
        {
            "audio_bytes": b"RIFF_DATA",
            "alignment": {"characters": ["a"]},
            "credits_spent": 77,
            "output_format": "pcm_24000",
            "meta": {"req": "1"},
        },
        default_credits=999,
        default_ext="flac",
    )
    assert audio_b == b"RIFF_DATA"
    assert align == {"characters": ["a"]}
    assert credits == 77
    assert ext == "pcm"
    assert meta == {"req": "1"}

    _, _, credits2, ext2, _ = _normalize_synthesis_output(
        {"audio_bytes": b"OPUS", "credits_spent": 0, "output_format": "opus_48000_128"},
        default_credits=50,
        default_ext="flac",
    )
    assert credits2 == 0
    assert ext2 == "opus"


@pytest.mark.asyncio
async def test_runner_cancelled_error_releases_credits_and_media_fails_before_tts(
    tmp_path: Path,
) -> None:
    container = build_container(_make_settings(tmp_path))
    _seed_project(container, project_id="proj_cancel")
    runner = ModularPipelineRunner(container)

    async def _cancelling_synth(_block: AudioBlockSpec) -> bytes:
        raise asyncio.CancelledError("operator cancelled task")

    with pytest.raises(asyncio.CancelledError):
        await runner.run(
            "proj_cancel",
            PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_cancel"),
            synthesizer=_cancelling_synth,
        )
    # Hard Guardrail #3: post-dispatch CancelledError MUST transition RESERVED -> UNKNOWN_OUTCOME
    # (never RELEASED) so billed cloud TTS spend is conservatively counted toward daily caps.
    with container.db.read_connection() as conn:
        cancel_rows = conn.execute(
            "SELECT status, est_credits FROM credit_ledger WHERE project_id = ?",
            ("proj_cancel",),
        ).fetchall()
    assert len(cancel_rows) >= 1
    assert all(str(r["status"]) == "UNKNOWN_OUTCOME" for r in cancel_rows)
    spent_after_cancel = container.ledger.daily_spent_or_reserved()
    assert spent_after_cancel == sum(int(r["est_credits"]) for r in cancel_rows)
    assert spent_after_cancel > 0

    # Invalid media fails BEFORE any paid TTS call or credit spend
    _seed_project(container, project_id="proj_bad_media_live", asset_refs=["vault/evil.exe"])
    synth_called = False

    def _should_not_run(_block: AudioBlockSpec) -> bytes:
        nonlocal synth_called
        synth_called = True
        return b"fLaC_should_not_run"

    with pytest.raises(PipelineExecutionError) as exc_info:
        await runner.run(
            "proj_bad_media_live",
            PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_bad_media"),
            synthesizer=_should_not_run,
        )
    assert exc_info.value.code == "media_validation_failed"
    assert synth_called is False
    assert container.ledger.daily_spent_or_reserved() == spent_after_cancel

    # _job_events capped at maxlen=256 and get_job_events returns a list
    run_events: list[dict[str, Any]] = []
    for i in range(300):
        runner._record_event("job_cap_test", f"ev_{i}", stage="DRAFT", run_events=run_events)
    stored = runner.get_job_events("job_cap_test")
    assert isinstance(stored, list)
    assert len(stored) == 256
    assert stored[0]["event"] == "ev_44"
    assert stored[-1]["event"] == "ev_299"


@pytest.mark.asyncio
async def test_runner_preflight_passes_project_id_and_fails_fast(tmp_path: Path) -> None:
    container = build_container(_make_settings(tmp_path, max_credits_per_job=40))
    _seed_project(container, project_id="proj_pf_cap")
    # Spend 30 credits on proj_pf_cap already -> remaining budget for this project is 10
    res = container.ledger.reserve(
        "proj_pf_cap", "h_prior", "elevenlabs_rest", "eleven_v4_turbo", 30, 30
    )
    container.ledger.commit(res, 30)

    runner = ModularPipelineRunner(container)
    synth_calls = 0

    def _synth(_block: AudioBlockSpec) -> bytes:
        nonlocal synth_calls
        synth_calls += 1
        return b"fLaC_audio"

    with pytest.raises(PipelineExecutionError) as exc_pf:
        await runner.run(
            "proj_pf_cap",
            PipelineRunOptions(dry_run=False, expected_max_credits=500),
            synthesizer=_synth,
        )
    assert exc_pf.value.status_code == 409
    assert exc_pf.value.code == "preflight_rejected"
    assert synth_calls == 0

    # API preflight endpoint also passes project_id
    app = create_app(_make_settings(tmp_path / "api_pf", max_credits_per_job=40))
    with TestClient(app) as client:
        api_container = app.state.container
        _seed_project(api_container, project_id="proj_api_pf")
        r_prior = api_container.ledger.reserve(
            "proj_api_pf", "h_api_prior", "elevenlabs_rest", "eleven_v4_turbo", 35, 35
        )
        api_container.ledger.commit(r_prior, 35)
        resp = client.post("/api/v1/projects/proj_api_pf/preflight")
        assert resp.status_code == 200
        pf = resp.json()["preflight"]
        assert pf["project_used_credits"] == 35
        assert pf["can_proceed"] is False


def test_cli_releases_reservation_on_base_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_settings(tmp_path).model_copy(
        update={"elevenlabs_api_key": SecretStr("el_" + "dummy_cli")}
    )
    container = build_container(cfg)

    class _CancelVoice:
        async def smoke_test_live(self, **_kwargs: Any) -> dict[str, Any]:
            raise KeyboardInterrupt("ctrl-c")

    monkeypatch.setattr(container.registry, "resolve", lambda *_a, **_kw: _CancelVoice())

    args = argparse.Namespace(voice_id="custom_voice_01", text="سلام تست")
    with pytest.raises(KeyboardInterrupt):
        _cmd_smoke_test_elevenlabs(container, args)
    assert container.ledger.daily_spent_or_reserved() == 0


def test_cas_put_atomic_preserves_promoted_blob_on_db_error_and_gc_tmp_sweep_and_lru_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = Database(tmp_path / "data" / "cas.db")
    cas = ContentAddressableStore(tmp_path / "assets" / "cas", db)

    # 1. DB upsert failure NEVER unlinks already-promoted content-addressed shard files
    key_fail = "e" * 64

    def _boom(**_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("disk full db error")

    monkeypatch.setattr(db, "upsert_media_blob", _boom)
    with pytest.raises(RuntimeError, match="disk full db error"):
        cas.put_atomic(key_fail, b"fLaC_orphan", {}, {}, ext="flac", pinned=False)
    shard = cas._shard_dir(key_fail)
    assert (shard / f"{key_fail}.flac").is_file()
    assert list(shard.glob(".tmp_*")) == []
    assert db.get_media_blob(key_fail) is None
    monkeypatch.undo()

    # 2. Stale .tmp_* (> 1h) swept while fresh .tmp_* survives
    stale_tmp = cas.cas_dir / "aa" / ".tmp_stale"
    fresh_tmp = cas.cas_dir / "aa" / ".tmp_fresh"
    stale_tmp.parent.mkdir(parents=True, exist_ok=True)
    stale_tmp.write_bytes(b"stale")
    fresh_tmp.write_bytes(b"fresh")
    two_hours_ago = time.time() - 7200
    os.utime(stale_tmp, (two_hours_ago, two_hours_ago))

    # 3. max_total_bytes LRU eviction removes oldest unpinned, preserves pinned
    k1 = "1" * 64
    k2 = "2" * 64
    k_pin = "3" * 64
    cas.put_atomic(k1, b"A" * 100, {}, {}, ext="flac", pinned=False)
    cas.put_atomic(k2, b"B" * 100, {}, {}, ext="flac", pinned=False)
    cas.put_atomic(k_pin, b"C" * 100, {}, {}, ext="flac", pinned=True)

    older = (datetime.now(UTC) - timedelta(hours=2)).isoformat()
    newer = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    with db.transaction(immediate=True) as conn:
        conn.execute("UPDATE media_blobs SET last_used_at = ? WHERE sha256 = ?", (older, k1))
        conn.execute("UPDATE media_blobs SET last_used_at = ? WHERE sha256 = ?", (newer, k2))

    evicted = cas.gc_unreferenced(max_age_days=30, max_total_bytes=200)
    assert evicted == 1
    assert not stale_tmp.exists()
    assert fresh_tmp.exists()
    assert cas.has(k1) is False
    assert cas.has(k2) is True
    assert cas.has(k_pin) is True


def test_ledger_reconcile_exclude_jobs_throttling_and_commit_after_reap(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    db = Database(settings.resolved_db_path())
    ledger = CreditLedger(db, settings)

    res_active = ledger.reserve("job_active", "h1", "elevenlabs_rest", "eleven_v4", 50, 50)
    res_stale = ledger.reserve("job_stale", "h2", "elevenlabs_rest", "eleven_v4", 60, 60)

    old_ts = (datetime.now(UTC) - timedelta(seconds=600)).isoformat()
    with db.transaction(immediate=True) as conn:
        conn.execute(
            "UPDATE credit_ledger SET created_at = ?, updated_at = ? "
            "WHERE reservation_id IN (?, ?)",
            (old_ts, old_ts, res_active, res_stale),
        )

    # Excluding active job preserves res_active and reaps only res_stale
    reaped = ledger.reconcile_stale_reservations(ttl_seconds=300, exclude_job_ids={"job_active"})
    assert reaped == 1
    active_row = ledger.get_reservation(res_active)
    stale_row = ledger.get_reservation(res_stale)
    assert active_row is not None and active_row["status"] == "RESERVED"
    assert stale_row is not None and stale_row["status"] == "RELEASED"

    # Committing real spend on a reservation already reaped to RELEASED restores COMMITTED + audit
    ledger.commit(res_stale, actual_credits=55)
    row = ledger.get_reservation(res_stale)
    assert row is not None
    assert row["status"] == "COMMITTED"
    assert row["actual_credits"] == 55
    audits = db.list_audit_logs(limit=10)
    assert any(
        a["action"] == "credit_commit_after_reap" and a["target"] == res_stale
        for a in audits
    )


# ----------------------------------------------------------------------
# 2. SSRF Fetch Wiring, Redaction, Durable Revocation & UTS #55
# ----------------------------------------------------------------------
@pytest.mark.asyncio
async def test_dubbing_signed_download_uses_ssrf_safe_fetch() -> None:
    dub = ElevenLabsDubbingV2Client()
    captured: list[httpx.Request] = []

    def _ok_handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200, content=b"ID3_SIGNED", headers={"content-type": "audio/mpeg"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_ok_handler)) as client:
        res = await dub.download_dubbed_audio(
            "dub_1",
            "en",
            signed_download_url="https://cdn.example.com/dub.mp3?sig=ok",
            client=client,
            url_resolver=lambda _h: ["93.184.216.34"],
        )
    assert res["audio_bytes"] == b"ID3_SIGNED"
    assert len(captured) == 1
    # DNS-pinned IP used in wire URL + original host preserved in Host header
    assert str(captured[0].url).startswith("https://93.184.216.34/")
    assert captured[0].headers["host"] == "cdn.example.com"

    # Redirects on signed_download_url are rejected by ssrf_safe_fetch
    def _redir_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "https://169.254.169.254/latest"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_redir_handler)) as redir_client:
        with pytest.raises(SecurityViolationError, match="redirect"):
            await dub.download_dubbed_audio(
                "dub_1",
                "en",
                signed_download_url="https://cdn.example.com/redir.mp3",
                client=redir_client,
                url_resolver=lambda _h: ["93.184.216.34"],
            )


@pytest.mark.asyncio
async def test_secret_redaction_patterns_extra_fields_loggers_and_gemini_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_runtime_secrets()
    try:
        gemini_tok = "AIza" + "SyDummyTestKey0123456789abcdefghijk"
        sk_dash = "sk-" + "dummyOpenAiKey1234567890"
        cookie_val = "payloadPart.sigPartValue99"
        amz_sig = "deadbeef1234567890abcdef"

        sample = (
            f"gemini={gemini_tok} x-goog-api-key: {gemini_tok} x-api-key=secret_hdr_1 "
            f"openai={sk_dash} Cookie: persiancraft_session={cookie_val}; "
            f"https://cdn.example.com/file?api_key=my_q_key&X-Amz-Signature={amz_sig}&token=tok123"
        )
        redacted = redact_secrets(sample)
        leaks = (
            gemini_tok,
            "secret_hdr_1",
            sk_dash,
            cookie_val,
            "my_q_key",
            amz_sig,
            "tok123",
        )
        for leak in leaks:
            assert leak not in redacted

        # SecretRedactingFilter scrubs custom extra fields on LogRecord
        flt = SecretRedactingFilter()
        rec = logging.LogRecord(
            name="uvicorn.access",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="ok",
            args=(),
            exc_info=None,
        )
        rec.__dict__["extra_url"] = f"https://example.com/dl?signature={amz_sig}"
        rec.__dict__["api_key"] = "plain_extra_api_key_val"
        flt.filter(rec)
        assert amz_sig not in str(rec.__dict__["extra_url"])
        assert rec.__dict__["api_key"] == "[REDACTED]"

        # ssrf_safe_fetch DNS timeout redacts query params in URL
        def _slow_resolver(_host: str) -> list[str]:
            time.sleep(0.2)
            return ["93.184.216.34"]

        with pytest.raises(SecurityViolationError) as exc_to:
            await ssrf_safe_fetch(
                f"https://slow.example.com/audio?api_key={amz_sig}",
                timeout=0.02,
                resolver=_slow_resolver,
            )
        assert amz_sig not in str(exc_to.value)
        assert "[REDACTED]" in str(exc_to.value)

        # GeminiFlashTtsProvider registers resolved key in runtime secret redactor
        gem_env_val = "custom_gemini_" + "runtime_key_xyz99"
        monkeypatch.setenv("PERSIANCRAFT_GEMINI_API_KEY", gem_env_val)
        provider = GeminiFlashTtsProvider()
        assert provider._resolve_api_key() == gem_env_val
        assert gem_env_val not in redact_secrets(f"err with {gem_env_val}")

        # build_container registers admin_password_hash & session_secret even in dev
        # and installs SecretRedactingFilter on uvicorn/httpx loggers
        dev_settings = _make_settings(tmp_path, env="development")
        build_container(dev_settings)
        assert dev_settings.get_session_secret() not in redact_secrets(
            f"leak {dev_settings.get_session_secret()}"
        )
        assert dev_settings.get_admin_password_hash() not in redact_secrets(
            f"leak {dev_settings.get_admin_password_hash()}"
        )
        for name in ("uvicorn", "uvicorn.access", "uvicorn.error", "httpx"):
            assert any(
                isinstance(f, SecretRedactingFilter) for f in logging.getLogger(name).filters
            )
    finally:
        clear_runtime_secrets()


def test_durable_sqlite_session_revocation_and_hmac_guard(tmp_path: Path) -> None:
    clear_revoked_tokens()
    db = Database(tmp_path / "data" / "rev.db")
    set_revocation_store(db)
    try:
        secret = "durable-revocation-secret-key-32b!"
        tok = sign_session_token("admin", secret, ttl_seconds=600)

        # Forged token with wrong secret is NOT accepted into revocation table
        forged = tok[:-4] + "XXXX"
        revoke_session_token(forged, secret=secret)
        assert is_token_revoked(forged) is False

        # Valid token revoked with secret persists in SQLite across simulated restart
        revoke_session_token(tok, secret=secret)
        assert is_token_revoked(tok) is True
        assert verify_session_token(tok, secret) is None

        # Clear in-memory cache (simulating process restart) -> still revoked via SQLite!
        clear_revoked_tokens()
        assert is_token_revoked(tok) is True
        assert verify_session_token(tok, secret) is None

        # Pruning removes expired rows from SQLite
        db.revoke_token("expired_nonce_1", time.time() - 10)
        assert db.is_token_revoked("expired_nonce_1") is False
        assert db.prune_revoked_tokens() >= 1
    finally:
        clear_revoked_tokens()
        set_revocation_store(None)


def test_uts55_line_break_spoofing_in_beat_spec_and_sanitize_script_text() -> None:
    # Valid Persian text with \n and ZWNJ is allowed
    ok = BeatSpec(
        id="b_ok",
        index=0,
        display_text="سلام می‌خواهم\nخط دوم را بنویسم",
        tts_text="سلام می‌خواهم\nخط دوم را بنویسم",
    )
    assert "\n" in ok.display_text

    # U+0085, U+2028, U+2029 rejected in both display_text and tts_text
    for bad_ch in ("\u0085", "\u2028", "\u2029"):
        with pytest.raises(ValidationError):
            BeatSpec(id="b_bad1", index=0, display_text=f"سلام {bad_ch} دنیا", tts_text="سلام")
        with pytest.raises(ValidationError):
            BeatSpec(id="b_bad2", index=0, display_text="سلام", tts_text=f"سلام {bad_ch} دنیا")

        sanitized = sanitize_script_text(f"سلام{bad_ch}دنیا\nمی\u200cشود")
        assert bad_ch not in sanitized
        assert "\n" in sanitized
        assert "\u200c" in sanitized


# ----------------------------------------------------------------------
# 3. Auth Rate Limit, Health Cache, Plugin Hardening, Prod Docs & Deploy
# ----------------------------------------------------------------------
def test_auth_login_rate_limit_cross_site_reject_and_audit_log(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path, auth_disabled=False))
    with TestClient(app) as client:
        # Cross-site Sec-Fetch-Site rejected with 403
        r_xs = client.post(
            "/api/v1/auth/login",
            json={"username": "admin", "password": "StrongPass!2026"},
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        assert r_xs.status_code == 403

        # 10 failed logins -> 401 each + audit_log login_failed; 11th -> 429 with Retry-After
        for _ in range(10):
            r_fail = client.post(
                "/api/v1/auth/login",
                json={"username": "admin", "password": "wrong-password"},
            )
            assert r_fail.status_code == 401

        r_limited = client.post(
            "/api/v1/auth/login",
            json={"username": "admin", "password": "StrongPass!2026"},
        )
        assert r_limited.status_code == 429
        assert int(r_limited.headers["retry-after"]) >= 1

        audits = app.state.container.db.list_audit_logs(limit=20)
        assert sum(1 for a in audits if a["action"] == "login_failed") == 10


def test_health_ready_caches_sqlite_probe_for_5s_and_supports_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        app.state.container.binary_locator = lambda name: f"/usr/bin/{name}"
        probe_calls = 0
        orig_probe = health_router._check_sqlite_read_only

        def _counting_probe(container: Any) -> dict[str, Any]:
            nonlocal probe_calls
            probe_calls += 1
            return orig_probe(container)

        monkeypatch.setattr(health_router, "_check_sqlite_read_only", _counting_probe)

        assert client.get("/api/v1/health/ready").status_code == 200
        assert client.get("/api/v1/health/ready").status_code == 200
        assert probe_calls == 1

        # Unauthenticated ?force=true cannot bypass TTL cache
        assert client.get("/api/v1/health/ready?force=true").status_code == 200
        assert probe_calls == 1


def test_plugin_commercial_safe_guard_rules_file_traversal_and_prod_docs_disabled(
    tmp_path: Path,
) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        # Non-commercial plugin (mms_q8_onnx has commercial_safe=False) blocked without opt-in
        r_block = client.patch(
            "/api/v1/plugins/mms_q8_onnx",
            json={"enabled": True},
        )
        assert r_block.status_code == 403

        # Attempting to modify commercial_safe via config_patch is strictly rejected (422)
        for bad_val in (True, False, None, "true", 1):
            r_override = client.patch(
                "/api/v1/plugins/mms_q8_onnx",
                json={"config_patch": {"commercial_safe": bad_val}},
            )
            assert r_override.status_code == 422
        r_comm_override = client.patch(
            "/api/v1/plugins/deterministic_qa_critic",
            json={"config_patch": {"commercial_safe": False}},
        )
        assert r_comm_override.status_code == 422

        # Explicit opt-in succeeds without flipping commercial_safe
        r_opt_in = client.patch(
            "/api/v1/plugins/mms_q8_onnx",
            json={"enabled": True, "allow_non_commercial": True},
        )
        assert r_opt_in.status_code == 200
        assert r_opt_in.json()["plugin"]["enabled"] is True
        assert r_opt_in.json()["plugin"]["config"]["commercial_safe"] is False

        # Traversal in rules_file via PATCH rejected with 422
        r_trav = client.patch(
            "/api/v1/plugins/deterministic_qa_critic",
            json={"config_patch": {"rules_file": "../../etc/passwd"}},
        )
        assert r_trav.status_code == 422

    # Direct DeterministicQaCritic._load_rules() also rejects traversal
    critic = DeterministicQaCritic(_make_settings(tmp_path / "qa_trav"))
    critic.manifest.config["rules_file"] = "../../../etc/passwd"
    with pytest.raises(ValueError, match="escapes config directory"):
        critic._load_rules()

    # Production env disables /docs, /redoc, /openapi.json
    prod_app = create_app(_make_settings(tmp_path / "prod", env="production"))
    with TestClient(prod_app) as prod_client:
        assert prod_client.get("/docs").status_code == 404
        assert prod_client.get("/redoc").status_code == 404
        assert prod_client.get("/openapi.json").status_code == 404


def test_deploy_systemd_render_and_caddyfile_hardening() -> None:
    render_unit = (REPO_ROOT / "deploy" / "persiancraft-render@.service").read_text(
        encoding="utf-8"
    )
    assert "SystemCallErrorNumber=EPERM" in render_unit
    assert "SystemCallFilter=@system-service" in render_unit
    deny_line = "SystemCallFilter=~@privileged @mount @raw-io @reboot @swap"
    allow_userns = "SystemCallFilter=chroot pivot_root unshare setns mount umount2"
    assert deny_line in render_unit
    assert allow_userns in render_unit
    assert render_unit.index(allow_userns) > render_unit.index(deny_line)
    assert "ProtectProc=invisible" in render_unit
    assert "InaccessiblePaths=-/opt/persiancraft/.env" in render_unit

    caddy = (REPO_ROOT / "deploy" / "Caddyfile.snippet").read_text(encoding="utf-8")
    assert "header_up Host {upstream_hostport}" not in caddy
    assert "@internal" in caddy
    assert "/metrics /docs* /openapi.json /redoc*" in caddy
    assert "respond @internal 404" in caddy


# ----------------------------------------------------------------------
# 4. Renderer BT.709 Parity, Zero Double-AAC & Teardown Hardening
# ----------------------------------------------------------------------
def test_renderer_bt709_zero_double_aac_and_teardown_parity() -> None:
    backend = Chrome158CdpFfmpegBackend()
    graph = CompositionGraphV1(
        project_id="p_bt709",
        width=1080,
        height=1920,
        fps=60,
        total_duration_ms=3000,
        safe_zone_profile="universal",
        safe_area=RectPx(x=60, y=250, width=840, height=1120),
    )

    # Python: arbitrary .m4a defaults to full 48kHz stereo AAC normalization (ADR-004)
    py_m4a_default = backend.build_ffmpeg_args(graph, Path("master_audio.m4a"), Path("out.mp4"))
    expected_vf = (
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
        "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
    )
    assert py_m4a_default[py_m4a_default.index("-vf") + 1] == expected_vf
    assert py_m4a_default[py_m4a_default.index("-color_range") + 1] == "tv"
    assert py_m4a_default[py_m4a_default.index("-c:a") + 1] == "aac"
    assert py_m4a_default[py_m4a_default.index("-ar") + 1] == "48000"
    assert py_m4a_default[py_m4a_default.index("-ac") + 1] == "2"

    # Python: verified mastered 48kHz stereo .m4a -> -c:a copy (zero double-AAC)
    py_m4a_copy = backend.build_ffmpeg_args(
        graph, Path("master_audio.m4a"), Path("out.mp4"), audio_stream_copy=True
    )
    assert py_m4a_copy[py_m4a_copy.index("-c:a") + 1] == "copy"
    assert "-af" not in py_m4a_copy
    assert "-b:a" not in py_m4a_copy

    # Python: .wav always re-encodes 192k AAC @ 48kHz even if audio_stream_copy=True
    py_wav = backend.build_ffmpeg_args(
        graph, Path("voice.wav"), Path("out.mp4"), audio_stream_copy=True
    )
    assert py_wav[py_wav.index("-c:a") + 1] == "aac"
    assert py_wav[py_wav.index("-ar") + 1] == "48000"

    # Node cdp_pipe.mjs exact parity + --audio-copy-verified CLI flag
    script = f"""
import {{ buildFfmpegArgs, parseCliArgs }} from {json.dumps(CDP_PIPE_MJS.as_uri())};
const jsM4aDefault = buildFfmpegArgs({{
  width: 1080, height: 1920, fps: 60, audioPath: "master_audio.m4a", outputPath: "out.mp4",
}});
const jsM4aCopy = buildFfmpegArgs({{
  width: 1080, height: 1920, fps: 60, audioPath: "master_audio.m4a", outputPath: "out.mp4",
  audioCopyVerified: true,
}});
const jsWav = buildFfmpegArgs({{
  width: 1080, height: 1920, fps: 60, audioPath: "voice.wav", outputPath: "out.mp4",
  audioCopyVerified: true,
}});
const cliDefault = parseCliArgs(["--bundle", "b.json", "--output", "out.mp4"]);
const cliVerified = parseCliArgs([
  "--bundle", "b.json", "--output", "out.mp4", "--audio-copy-verified",
]);
console.log(JSON.stringify({{ jsM4aDefault, jsM4aCopy, jsWav, cliDefault, cliVerified }}));
"""
    proc = subprocess.run(  # noqa: S603
        [NODE_BIN, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    js_res = json.loads(proc.stdout)
    assert js_res["jsM4aDefault"] == py_m4a_default[1:]
    assert js_res["jsM4aCopy"] == py_m4a_copy[1:]
    assert js_res["jsWav"] == py_wav[1:]
    assert js_res["cliDefault"]["audioCopyVerified"] is False
    assert js_res["cliVerified"]["audioCopyVerified"] is True

    # Structural verification of all teardown leak fixes in cdp_pipe.mjs
    mjs_src = CDP_PIPE_MJS.read_text(encoding="utf-8")
    assert "detached: true" in mjs_src
    assert "process.kill(-proc.pid" in mjs_src
    assert "ffmpegExitPromise.catch(" in mjs_src
    assert "closeAllConnections" in mjs_src
    assert "AbortSignal.timeout(2000)" in mjs_src
    assert 'process.once("SIGTERM"' in mjs_src
    assert 'process.once("SIGINT"' in mjs_src
    assert mjs_src.rindex('process.off("SIGTERM"') > mjs_src.rindex("cleanupTempDir();")
    assert mjs_src.rindex('process.off("SIGINT"') > mjs_src.rindex("cleanupTempDir();")


# ----------------------------------------------------------------------
# 5. CR14 CodeRabbit Remediation Regression Tests
# ----------------------------------------------------------------------
def test_uvicorn_access_formatter_preserves_5_tuple_and_redacts_query_token() -> None:
    from uvicorn.logging import AccessFormatter

    flt = SecretRedactingFilter()
    record = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg='%s - "%s %s HTTP/%s" %d',
        args=("127.0.0.1:54321", "GET", "/api/v1/events?token=ultraSecretTok777", "1.1", 200),
        exc_info=None,
    )
    assert flt.filter(record) is True
    assert isinstance(record.args, tuple)
    assert len(record.args) == 5

    formatter = AccessFormatter(
        fmt='%(levelprefix)s %(client_addr)s - "%(request_line)s" %(status_code)s',
        use_colors=False,
    )
    formatted = formatter.format(record)
    assert "ultraSecretTok777" not in formatted
    assert "[REDACTED]" in formatted
    assert "127.0.0.1:54321" in formatted
    assert "200" in formatted


def test_revocation_persists_to_sqlite_before_memory_so_failures_are_retryable(
    tmp_path: Path,
) -> None:
    clear_revoked_tokens()
    db = Database(tmp_path / "data" / "retry_rev.db")
    secret = "retryable-revocation-secret-32b!!"
    tok = sign_session_token("admin", secret, ttl_seconds=600)

    class _FlakyStore:
        def __init__(self, inner: Database) -> None:
            self.inner = inner
            self.fail_next = True

        def revoke_token(self, nonce: str, expires_at: float) -> None:
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("sqlite busy lock timeout")
            self.inner.revoke_token(nonce, expires_at)

        def is_token_revoked(self, nonce: str, now: float | None = None) -> bool:
            return self.inner.is_token_revoked(nonce, now)

    flaky = _FlakyStore(db)
    set_revocation_store(flaky)
    try:
        with pytest.raises(RuntimeError, match="sqlite busy"):
            revoke_session_token(tok, secret=secret)
        # Memory cache MUST NOT be poisoned when durable SQLite write failed
        assert is_token_revoked(tok) is False
        assert verify_session_token(tok, secret) == "admin"

        # Retry succeeds and persists durably
        revoke_session_token(tok, secret=secret)
        assert is_token_revoked(tok) is True
        assert verify_session_token(tok, secret) is None
    finally:
        clear_revoked_tokens()
        set_revocation_store(None)


def test_cas_v3_clamps_before_rounding_stereo_pan_boundary_and_preserves_preexisting_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. eleven_v3 stability clamping happens BEFORE 4-decimal rounding (0.38001 -> 0.5, not 0.0)
    k_edge_low = compute_audio_cache_key(
        text_norm="سلام",
        voice_id="v1",
        model_id="eleven_v3",
        voice_settings={"stability": 0.38001},
        pronunciation_dict_ver="v1",
        output_format="flac",
        lang="fa",
        seed=1,
    )
    k_mid = compute_audio_cache_key(
        text_norm="سلام",
        voice_id="v1",
        model_id="eleven_v3",
        voice_settings={"stability": 0.5},
        pronunciation_dict_ver="v1",
        output_format="flac",
        lang="fa",
        seed=1,
    )
    k_zero = compute_audio_cache_key(
        text_norm="سلام",
        voice_id="v1",
        model_id="eleven_v3",
        voice_settings={"stability": 0.0},
        pronunciation_dict_ver="v1",
        output_format="flac",
        lang="fa",
        seed=1,
    )
    assert k_edge_low == k_mid
    assert k_edge_low != k_zero

    # 2. stereo_pan non-zero boundary (0.0 vs +0.00001 vs -0.00001) never collides
    k_pan_0 = compute_audio_cache_key(
        text_norm="سلام",
        voice_id="v1",
        model_id="eleven_v4",
        voice_settings={"stereo_pan": 0.0},
        pronunciation_dict_ver="v1",
        output_format="flac",
        lang="fa",
        seed=1,
    )
    k_pan_pos = compute_audio_cache_key(
        text_norm="سلام",
        voice_id="v1",
        model_id="eleven_v4",
        voice_settings={"stereo_pan": 0.00001},
        pronunciation_dict_ver="v1",
        output_format="flac",
        lang="fa",
        seed=1,
    )
    k_pan_neg = compute_audio_cache_key(
        text_norm="سلام",
        voice_id="v1",
        model_id="eleven_v4",
        voice_settings={"stereo_pan": -0.00001},
        pronunciation_dict_ver="v1",
        output_format="flac",
        lang="fa",
        seed=1,
    )
    assert len({k_pan_0, k_pan_pos, k_pan_neg}) == 3

    # 3. put_atomic DB failure NEVER unlinks pre-existing shard files from a concurrent writer
    db = Database(tmp_path / "data" / "cas_race.db")
    cas = ContentAddressableStore(tmp_path / "assets" / "cas", db)
    key = "a" * 64
    first = cas.put_atomic(key, b"fLaC_published", {"ok": True}, {"v": 1}, ext="flac", pinned=True)
    audio_path = Path(first["audio_path"])
    assert audio_path.is_file()

    def _boom(**_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("transient db error")

    monkeypatch.setattr(db, "upsert_media_blob", _boom)
    with pytest.raises(RuntimeError, match="transient db error"):
        cas.put_atomic(key, b"fLaC_overwrite", {"ok": True}, {"v": 2}, ext="flac", pinned=True)
    assert audio_path.is_file()


@pytest.mark.asyncio
async def test_ledger_active_job_protection_atomic_audit_dedup_cached_zero_spend_and_hook_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    container = build_container(_make_settings(tmp_path, daily_credit_cap=100))
    # Seed project with identical hook + body text to verify cold dedup + hook pin on hit
    same_text = "سلام دنیا این جمله تکراری است."
    spec_dup = ProjectSpecV1(
        project_meta=ProjectMeta(id="proj_dup", title="تست تکراری", lang="fa"),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text=same_text,
                tts_text=same_text,
            ),
            BeatSpec(
                id="b1",
                index=1,
                is_hook=False,
                display_text=same_text,
                tts_text=same_text,
            ),
        ],
        audio_config=AudioConfigSpec(
            voice_provider="elevenlabs_rest",
            voice_id="voice_fa_01",
            model_id="eleven_v4",
        ),
    )
    container.db.upsert_project(
        project_id=spec_dup.project_meta.id,
        title=spec_dup.project_meta.title,
        status=spec_dup.project_meta.status.value,
        spec_json=spec_dup.model_dump_json(),
    )
    blocks = build_semantic_audio_blocks(spec_dup)
    assert len(blocks) == 2
    assert blocks[0].cache_key == blocks[1].cache_key

    # 1. Cold cache keys are deduplicated in preflight (counted once, not twice)
    pf = container.ledger.estimate_project_preflight(blocks, set(), project_id="proj_dup")
    single_est = estimate_tts_credits(blocks[0].combined_tts_text, "eleven_v4")
    assert pf["total_estimated_credits"] == single_est
    assert pf["saved_credits"] == single_est
    assert pf["uncached_count"] == 1
    assert pf["cached_count"] == 1

    # 2. Live synthesis protects active reservation from stale reaping
    runner = ModularPipelineRunner(container)
    reaped_during_synth: list[int] = []

    async def _slow_synth(block: AudioBlockSpec) -> bytes:
        old_ts = (datetime.now(UTC) - timedelta(seconds=600)).isoformat()
        with container.db.transaction(immediate=True) as conn:
            conn.execute("UPDATE credit_ledger SET created_at = ?", (old_ts,))
        reaped_during_synth.append(container.ledger.reconcile_stale_reservations(ttl_seconds=300))
        return b"fLaC_live_" + block.cache_key[:6].encode("ascii")

    res = await runner.run(
        "proj_dup",
        PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_active_synth"),
        synthesizer=_slow_synth,
    )
    assert reaped_during_synth == [0]
    assert res.blocks_synthesized == 1
    assert res.blocks_cached == 1

    # 3. Hook CAS hit pins an existing unpinned CAS entry
    container.cas.set_pinned(blocks[0].cache_key, False)
    blob_before = container.db.get_media_blob(blocks[0].cache_key)
    assert blob_before is not None and blob_before["pinned"] == 0

    # 4. Zero-spend 100% CAS hit run succeeds even when daily_used > lowered daily_credit_cap
    with container.db.transaction(immediate=True) as conn:
        conn.execute(
            """
            INSERT INTO credit_ledger(
                reservation_id, project_id, block_hash, provider, model_id,
                est_credits, actual_credits, status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'COMMITTED', ?, ?)
            """,
            (
                "res_over_cap",
                "other_proj",
                "h_over",
                "elevenlabs_rest",
                "eleven_v4",
                500,
                500,
                datetime.now(UTC).isoformat(),
                datetime.now(UTC).isoformat(),
            ),
        )
    pf_cached = container.ledger.estimate_project_preflight(
        blocks, {blocks[0].cache_key}, project_id="proj_dup"
    )
    assert pf_cached["total_estimated_credits"] == 0
    assert pf_cached["can_proceed"] is True

    res_cached = await runner.run(
        "proj_dup",
        PipelineRunOptions(dry_run=False, expected_max_credits=0, job_id="job_cached_zero"),
    )
    assert res_cached.credits_spent == 0
    assert res_cached.blocks_cached == 2
    blob_after = container.db.get_media_blob(blocks[0].cache_key)
    assert blob_after is not None and blob_after["pinned"] == 1

    # 5. Recovery commit writes audit_log inside the SAME transaction (no external append_audit_log)
    with container.db.transaction(immediate=True) as conn:
        conn.execute("DELETE FROM credit_ledger WHERE reservation_id = 'res_over_cap'")
    res_rec = container.ledger.reserve("proj_rec", "h_rec", "elevenlabs_rest", "eleven_v4", 10, 10)
    container.ledger.release(res_rec)
    monkeypatch.setattr(
        container.db,
        "append_audit_log",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("external audit must not be called")),
    )
    container.ledger.commit(res_rec, actual_credits=10)
    monkeypatch.undo()
    rec_row = container.ledger.get_reservation(res_rec)
    assert rec_row is not None and rec_row["status"] == "COMMITTED"
    assert any(
        a["action"] == "credit_commit_after_reap" and a["target"] == res_rec
        for a in container.db.list_audit_logs(limit=10)
    )

    # 6. API /preflight reconciles stale reservations before checking can_proceed
    app = create_app(_make_settings(tmp_path / "pf_reap", daily_credit_cap=100))
    with TestClient(app) as client:
        api_c = app.state.container
        _seed_project(api_c, project_id="proj_api_stale")
        stale_id = api_c.ledger.reserve(
            "proj_abandoned", "h_ab", "elevenlabs_rest", "eleven_v4", 95, 95
        )
        old_ts = (datetime.now(UTC) - timedelta(seconds=600)).isoformat()
        with api_c.db.transaction(immediate=True) as conn:
            conn.execute(
                "UPDATE credit_ledger SET created_at = ? WHERE reservation_id = ?",
                (old_ts, stale_id),
            )
        resp = client.post("/api/v1/projects/proj_api_stale/preflight")
        assert resp.status_code == 200
        assert resp.json()["preflight"]["can_proceed"] is True
        stale_after = api_c.ledger.get_reservation(stale_id)
        assert stale_after is not None and stale_after["status"] == "RELEASED"


@pytest.mark.asyncio
async def test_dubbing_signed_download_does_not_close_caller_transport() -> None:
    dub = ElevenLabsDubbingV2Client()
    close_calls = 0

    class _TrackingTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=b"ID3_OK", headers={"content-type": "audio/mpeg"})

        async def aclose(self) -> None:
            nonlocal close_calls
            close_calls += 1

    async with httpx.AsyncClient(transport=_TrackingTransport()) as client:
        res = await dub.download_dubbed_audio(
            "dub_keepalive",
            "en",
            signed_download_url="https://cdn.example.com/dub.mp3?sig=1",
            client=client,
            url_resolver=lambda _h: ["93.184.216.34"],
        )
        assert res["audio_bytes"] == b"ID3_OK"
        # Borrowed transport MUST still be open after ssrf_safe_fetch returns
        assert close_calls == 0
        follow_up = await client.get("https://cdn.example.com/health")
        assert follow_up.status_code == 200
    assert close_calls == 1


def test_cdp_pipe_terminate_process_group_kills_stubborn_grandchild_after_leader_exit() -> None:
    script = f"""
import {{ spawn }} from "node:child_process";
import {{ setTimeout as delay }} from "node:timers/promises";
import {{ terminateChildProcess }} from {json.dumps(CDP_PIPE_MJS.as_uri())};

// Leader spawns a SIGTERM-ignoring grandchild, prints its pid, then exits immediately.
const grandCode = "process.on('SIGTERM', () => {{}}); setInterval(() => {{}}, 1000);";
const leaderCode = `
  const {{ spawn }} = require("node:child_process");
  const grand = spawn(process.execPath, ["-e", ${{JSON.stringify(grandCode)}}], {{
    stdio: "ignore",
  }});
  console.log(String(grand.pid));
  process.exit(0);
`;
const proc = spawn(process.execPath, ["-e", leaderCode], {{
  detached: true,
  stdio: ["ignore", "pipe", "pipe"],
}});
let out = "";
let errOut = "";
proc.stdout.on("data", (d) => {{ out += d.toString("utf8"); }});
proc.stderr.on("data", (d) => {{ errOut += d.toString("utf8"); }});
await new Promise((r) => proc.once("close", r));
const grandPid = Number(out.trim());
if (!Number.isInteger(grandPid) || grandPid <= 0) {{
  throw new Error("Invalid grandPid: " + out + " stderr=" + errOut);
}}
// Confirm grandchild is alive after leader exited
process.kill(grandPid, 0);
await terminateChildProcess(proc, {{ processGroup: true, graceMs: 150 }});
await delay(50);
let stillAlive = false;
try {{
  process.kill(grandPid, 0);
  stillAlive = true;
}} catch (err) {{
  stillAlive = err?.code !== "ESRCH";
}}
console.log(JSON.stringify({{ grandPid, stillAlive }}));
"""
    proc = subprocess.run(  # noqa: S603
        [NODE_BIN, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["stillAlive"] is False
