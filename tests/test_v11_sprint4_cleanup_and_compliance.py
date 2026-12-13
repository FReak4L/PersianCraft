"""Sprint 4 Track A regression suite: deletion-test simplifications & R11 live disclosure gate."""

from __future__ import annotations

import logging
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from persiancraft.compositor import linter as linter_mod
from persiancraft.compositor.graph import resolve_effective_spec
from persiancraft.compositor.linter import ProjectLinter
from persiancraft.core.db import Database
from persiancraft.core.domain import (
    AudioConfigSpec,
    BeatSpec,
    BrandKitSpec,
    DisclosureProfile,
    ProjectMeta,
    ProjectSpecV1,
    VoiceProvenance,
)
from persiancraft.core.ledger import CreditLedger
from persiancraft.core.security import (
    SecretRedactingFilter,
    SecurityViolationError,
    _is_blocked_ip,
    clear_runtime_secrets,
    register_runtime_secret,
    validate_external_url,
)
from persiancraft.core.settings import Settings
from persiancraft.providers.aligner.adapters import (
    ElevenLabsNativeAligner,
    FasterWhisperStableTsAligner,
    MmsOnnxQ8Aligner,
    _build_fallback_timeline,
)
from persiancraft.providers.voice import elevenlabs_rest as elevenlabs_mod

REPO_ROOT = Path(__file__).resolve().parents[1]
MIGRATIONS_DIR = REPO_ROOT / "migrations"


def _make_disclosure_spec(
    *,
    voice_provenance: VoiceProvenance,
    realistic_synthetic_visuals: bool = False,
    studio_disclosure_confirmed: bool = False,
) -> ProjectSpecV1:
    return ProjectSpecV1(
        project_meta=ProjectMeta(id="proj_r11", title="تست افشای رسانه مصنوعی", lang="fa"),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="سلام دنیا",
                tts_text="سلام دنیا",
                target_duration_ms=2500,
            ),
        ],
        audio_config=AudioConfigSpec(
            voice_provider="elevenlabs_rest",
            voice_id="voice_fa_modern_01",
            model_id="eleven_v4_turbo",
        ),
        disclosure=DisclosureProfile(
            voice_provenance=voice_provenance,
            realistic_synthetic_visuals=realistic_synthetic_visuals,
            studio_disclosure_confirmed=studio_disclosure_confirmed,
        ),
    )


def test_legacy_default_voice_ids_single_source_of_truth() -> None:
    assert linter_mod.LEGACY_DEFAULT_VOICE_IDS is elevenlabs_mod.LEGACY_DEFAULT_VOICE_IDS
    assert len(linter_mod.LEGACY_DEFAULT_VOICE_IDS) == 9


def test_r11_synthetic_disclosure_gate_warn_dry_run_vs_error_live_run() -> None:
    linter = ProjectLinter()
    unconfirmed_synthetic = _make_disclosure_spec(
        voice_provenance=VoiceProvenance.STOCK_AI,
        realistic_synthetic_visuals=True,
        studio_disclosure_confirmed=False,
    )

    # Dry-run (default live_run=False): emits WARN and passes
    dry_report = linter.lint(unconfirmed_synthetic)
    dry_r11 = [i for i in dry_report.issues if i.rule_id == "R11_SYNTHETIC_DISCLOSURE_GATE"]
    assert len(dry_r11) == 1
    assert dry_r11[0].severity == "WARN"
    assert dry_report.passed is True

    # Live run (live_run=True): escalates to ERROR and blocks (passed=False)
    live_report = linter.lint(unconfirmed_synthetic, live_run=True)
    live_r11 = [i for i in live_report.issues if i.rule_id == "R11_SYNTHETIC_DISCLOSURE_GATE"]
    assert len(live_r11) == 1
    assert live_r11[0].severity == "ERROR"
    assert live_report.passed is False

    # Confirmed synthetic project passes even in live_run=True
    confirmed_synthetic = _make_disclosure_spec(
        voice_provenance=VoiceProvenance.STOCK_AI,
        realistic_synthetic_visuals=True,
        studio_disclosure_confirmed=True,
    )
    confirmed_report = linter.lint(confirmed_synthetic, live_run=True)
    assert all(i.rule_id != "R11_SYNTHETIC_DISCLOSURE_GATE" for i in confirmed_report.issues)
    assert confirmed_report.passed is True

    # Exempt non-synthetic projects pass in live_run=True without confirmation
    for exempt_prov in (VoiceProvenance.HUMAN_RAW, VoiceProvenance.OWN_CLONE):
        exempt_spec = _make_disclosure_spec(
            voice_provenance=exempt_prov,
            realistic_synthetic_visuals=False,
            studio_disclosure_confirmed=False,
        )
        exempt_report = linter.lint(exempt_spec, live_run=True)
        assert all(i.rule_id != "R11_SYNTHETIC_DISCLOSURE_GATE" for i in exempt_report.issues)
        assert exempt_report.passed is True


def test_resolve_effective_spec_and_r11_preserve_explicit_own_clone_over_brand_kit_stock_ai() -> (
    None
):
    linter = ProjectLinter()
    stock_brand_kit = BrandKitSpec(
        id="bk_stock_ai",
        name="کانال صدای استوک",
        voice_provenance=VoiceProvenance.STOCK_AI,
    )

    # 1. Explicit project voice_provenance=OWN_CLONE MUST NOT be overwritten by BrandKit STOCK_AI.
    explicit_own = _make_disclosure_spec(
        voice_provenance=VoiceProvenance.OWN_CLONE,
        realistic_synthetic_visuals=False,
        studio_disclosure_confirmed=False,
    )
    assert "voice_provenance" in explicit_own.disclosure.model_fields_set
    eff_explicit = resolve_effective_spec(explicit_own, stock_brand_kit)
    assert eff_explicit.disclosure.voice_provenance == VoiceProvenance.OWN_CLONE
    report_explicit = linter.lint(explicit_own, brand_kit=stock_brand_kit, live_run=True)
    assert report_explicit.passed is True
    assert all(i.rule_id != "R11_SYNTHETIC_DISCLOSURE_GATE" for i in report_explicit.issues)

    # Works cleanly through model_validate_json() and model_copy().
    json_explicit = ProjectSpecV1.model_validate_json(explicit_own.model_dump_json())
    assert "voice_provenance" in json_explicit.disclosure.model_fields_set
    assert (
        resolve_effective_spec(json_explicit, stock_brand_kit).disclosure.voice_provenance
        == VoiceProvenance.OWN_CLONE
    )
    copied_explicit = json_explicit.model_copy(deep=True)
    assert "voice_provenance" in copied_explicit.disclosure.model_fields_set
    assert linter.lint(copied_explicit, brand_kit=stock_brand_kit, live_run=True).passed is True

    # 2. Omitted voice_provenance STILL inherits BrandKit STOCK_AI and triggers live R11 ERROR.
    omitted_spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="proj_omitted_vp", title="تست ارث‌بری برندکیت", lang="fa"),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="سلام دنیا",
                tts_text="سلام دنیا",
                target_duration_ms=2500,
            ),
        ],
        audio_config=AudioConfigSpec(
            voice_provider="elevenlabs_rest",
            voice_id="voice_fa_modern_01",
            model_id="eleven_v4_turbo",
        ),
    )
    assert "voice_provenance" not in omitted_spec.disclosure.model_fields_set
    eff_omitted = resolve_effective_spec(omitted_spec, stock_brand_kit)
    assert eff_omitted.disclosure.voice_provenance == VoiceProvenance.STOCK_AI
    report_omitted = linter.lint(omitted_spec, brand_kit=stock_brand_kit, live_run=True)
    assert report_omitted.passed is False
    r11 = [i for i in report_omitted.issues if i.rule_id == "R11_SYNTHETIC_DISCLOSURE_GATE"]
    assert len(r11) == 1 and r11[0].severity == "ERROR"

    # JSON with disclosure omitted also inherits BrandKit STOCK_AI.
    omitted_json = ProjectSpecV1.model_validate_json(
        '{"project_meta":{"id":"proj_omitted_json","title":"تست","lang":"fa"},'
        '"beats":[{"id":"b0","index":0,"is_hook":true,"display_text":"سلام",'
        '"tts_text":"سلام","target_duration_ms":2500}],'
        '"audio_config":{"voice_provider":"elevenlabs_rest","voice_id":"v1","model_id":"eleven_v4_turbo"}}'
    )
    assert "voice_provenance" not in omitted_json.disclosure.model_fields_set
    assert (
        resolve_effective_spec(omitted_json, stock_brand_kit).disclosure.voice_provenance
        == VoiceProvenance.STOCK_AI
    )


def test_legacy_systemd_unit_moved_out_of_deploy_dir() -> None:
    legacy_path = REPO_ROOT / "docs" / "legacy" / "persiancraft.service"
    old_path = REPO_ROOT / "deploy" / "persiancraft.service"

    assert not legacy_path.exists()
    assert not old_path.exists()
    assert not (REPO_ROOT / "deploy" / "persiancraft-render.service").exists()
    assert (REPO_ROOT / "deploy" / "persiancraft-api.service").is_file()
    assert (REPO_ROOT / "deploy" / "persiancraft-render@.service").is_file()


def test_build_fallback_timeline_shared_parity_across_aligners(tmp_path: Path) -> None:
    audio_path = tmp_path / "dummy.wav"
    text = "سلام آزمایشگاه هوش مصنوعی"

    direct = _build_fallback_timeline("elevenlabs_native_ts", text, known_duration_ms=2000)
    assert direct.source_aligner == "elevenlabs_native_ts"
    assert direct.total_duration_ms == 2000
    assert len(direct.words) == 4
    assert direct.words[-1].end_ms == 2000
    assert all("drift_fallback" not in entry for entry in direct.token_crosswalk)

    drift = _build_fallback_timeline(
        "elevenlabs_native_ts", text, known_duration_ms=2000, drift_fallback=True
    )
    assert drift.source_aligner == "elevenlabs_native_ts:drift_fallback"
    assert drift.total_duration_ms == 2000
    assert all(entry.get("drift_fallback") is True for entry in drift.token_crosswalk)

    # Native aligner no-alignment fallback matches helper exactly
    native = ElevenLabsNativeAligner()
    native_tl = native.align(audio_path, text, raw_alignment={"audio_duration_ms": 2000})
    assert native_tl == drift  # empty characters triggers drift fallback

    native_none = native.align(audio_path, text, raw_alignment=None)
    assert native_none == _build_fallback_timeline(native.manifest.id, text)

    # Faster-Whisper offline aligner fallback matches helper exactly
    fw = FasterWhisperStableTsAligner()
    fw_tl = fw.align(audio_path, text, raw_alignment={"audio_duration_ms": 2000})
    assert fw_tl == _build_fallback_timeline(fw.manifest.id, text, known_duration_ms=2000)

    # MMS offline aligner fallback matches helper exactly
    mms = MmsOnnxQ8Aligner()
    mms_tl = mms.align(audio_path, text, raw_alignment=None, allow_non_commercial=True)
    assert mms_tl == _build_fallback_timeline(mms.manifest.id, text)


def test_paired_migration_apply_and_rollback_parity(tmp_path: Path) -> None:
    db = Database(tmp_path / "data" / "mig.db")
    assert db.get_schema_version() == 3

    rb3 = db.rollback_paired_migration(3, MIGRATIONS_DIR)
    assert rb3 == {
        "action": "rollback",
        "version": 3,
        "name": "ledger_and_job_indexes",
        "user_version": 2,
        "rolled_back": True,
    }
    assert db.get_schema_version() == 2

    rb = db.rollback_paired_migration(2, MIGRATIONS_DIR)
    assert rb == {
        "action": "rollback",
        "version": 2,
        "name": "disclosure_records",
        "user_version": 1,
        "rolled_back": True,
    }
    assert db.get_schema_version() == 1

    ap = db.apply_paired_migration(2, MIGRATIONS_DIR)
    assert ap == {
        "action": "apply",
        "version": 2,
        "name": "disclosure_records",
        "user_version": 2,
        "applied": True,
    }
    assert db.get_schema_version() == 2

    ap3 = db.apply_paired_migration(3, MIGRATIONS_DIR)
    assert ap3 == {
        "action": "apply",
        "version": 3,
        "name": "ledger_and_job_indexes",
        "user_version": 3,
        "applied": True,
    }
    assert db.get_schema_version() == 3

    with pytest.raises(ValueError, match="positive integer"):
        db.apply_paired_migration(0, MIGRATIONS_DIR)
    with pytest.raises(ValueError, match="not found"):
        db.rollback_paired_migration(999, MIGRATIONS_DIR)


def test_ledger_sum_credits_since_parity(tmp_path: Path) -> None:
    db = Database(tmp_path / "data" / "ledger.db")
    settings = Settings(
        env="test",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        daily_credit_cap=10_000,
        max_credits_per_job=5_000,
    )
    ledger = CreditLedger(db, settings)

    r1 = ledger.reserve("proj_a", "blk1", "elevenlabs_rest", "eleven_v4_turbo", 120, 240)
    ledger.commit(r1, 95)
    r2 = ledger.reserve("proj_a", "blk2", "elevenlabs_rest", "eleven_v4_turbo", 80, 160)
    r3 = ledger.reserve("proj_b", "blk3", "elevenlabs_rest", "eleven_v4_turbo", 50, 100)
    ledger.release(r3)
    r4 = ledger.reserve("proj_b", "blk4", "elevenlabs_rest", "eleven_v4_turbo", 200, 400)

    assert r2 and r4
    cutoff = (datetime.now(UTC) - timedelta(hours=24)).isoformat()
    future_cutoff = (datetime.now(UTC) + timedelta(hours=1)).isoformat()

    with db.read_connection() as conn:
        assert ledger._sum_credits_since(conn, since_iso=cutoff) == 95 + 80 + 200
        assert ledger._sum_credits_since(conn, since_iso=cutoff, statuses=("COMMITTED",)) == 95
        assert ledger._sum_credits_since(conn, since_iso=cutoff, statuses=("RESERVED",)) == 280
        assert ledger._sum_credits_since(conn, since_iso=cutoff, statuses=("RELEASED",)) == 0
        assert ledger._sum_credits_since(conn, since_iso=cutoff, statuses=()) == 0
        assert ledger._sum_credits_since(conn, since_iso=future_cutoff) == 0
        assert ledger._sum_credits_since(conn, project_id="proj_a") == 95 + 80
        assert ledger._sum_credits_since(conn, project_id="proj_b") == 200

    assert ledger.daily_spent_or_reserved() == 375


def test_security_fec0_site_local_blocked_and_log_filter_single_pass() -> None:
    assert _is_blocked_ip("fec0::1") is True
    assert _is_blocked_ip("feff:ffff::1") is True
    assert _is_blocked_ip("2606:2800:220:1:248:1893:25c8:1946") is False
    with pytest.raises(SecurityViolationError):
        validate_external_url("https://sitelocal.example/", resolver=lambda _h: ["fec0::1"])

    clear_runtime_secrets()
    secret_val = "s4_runtime_secret_tok_98765"
    register_runtime_secret(secret_val)
    try:
        flt = SecretRedactingFilter()
        try:
            raise RuntimeError(f"boom {secret_val}")
        except RuntimeError:
            exc_info = sys.exc_info()

        rec = logging.LogRecord(
            name="persiancraft.s4",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="failed %s",
            args=(secret_val,),
            exc_info=exc_info,
        )
        rec.__dict__["api_key"] = "plain_key_value"
        assert flt.filter(rec) is True
        assert secret_val not in str(rec.msg)
        assert rec.exc_info is None
        assert rec.exc_text is not None and secret_val not in rec.exc_text
        assert rec.__dict__["api_key"] == "[REDACTED]"
    finally:
        clear_runtime_secrets()
