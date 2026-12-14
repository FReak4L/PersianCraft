"""Deterministic ecc:eval-harness runner computing pass@k and pass^k (`pass^3 = 1.00`)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import functools
import json
import re
import secrets
import struct
import subprocess
import sys
import tempfile
import threading
import wave
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from persiancraft.api.app import create_app
from persiancraft.compositor.graph import (
    DEFAULT_SAFE_ZONES,
    CompositionGraphBuilder,
    check_safe_zone,
)
from persiancraft.compositor.linter import ProjectLinter
from persiancraft.core import security as security_mod
from persiancraft.core.container import build_container
from persiancraft.core.db import Database
from persiancraft.core.domain import (
    AudioConfigSpec,
    BeatSpec,
    DisclosureProfile,
    ProjectMeta,
    ProjectSpecV1,
    RectPx,
    SafeZonePolicy,
    VoiceProvenance,
    WordTimelineV1,
    WordTiming,
)
from persiancraft.core.ledger import CreditGovernorError, CreditLedger, estimate_tts_credits
from persiancraft.core.persian import ZWNJ
from persiancraft.core.persian_tones import check_tone_register_consistency
from persiancraft.core.plugins import PluginRegistry
from persiancraft.core.security import (
    SecurityViolationError,
    hash_password,
    reject_line_break_spoofing,
    set_revocation_store,
)
from persiancraft.core.settings import Settings
from persiancraft.pipeline.media_qa import (
    RECEIPT_SCHEMA,
    _canonical_sha256,
    sha256_file,
    verify_receipt,
    write_receipt,
)
from persiancraft.pipeline.runner import (
    ModularPipelineRunner,
    PipelineRunOptions,
    _rescale_word_timeline_for_atempo,
)
from persiancraft.providers.aligner.adapters import (
    ElevenLabsNativeAligner,
    FasterWhisperStableTsAligner,
    MmsOnnxQ8Aligner,
)
from persiancraft.providers.audio.master import FfmpegTwoPassAudioMaster
from persiancraft.providers.builtin import register_builtin_plugins
from persiancraft.providers.export.adapters import MultiPlatformExportProvider
from persiancraft.providers.media.matting import CommercialMattingProvider
from persiancraft.providers.persian_nlp import compute_persian_wer
from persiancraft.providers.persian_nlp.adapters import (
    PersianG2pTinyAdapter,
    PersianTextPipeline,
    ShekarNormalizerAdapter,
)
from persiancraft.providers.render.ass_captions import build_ass_subtitles
from persiancraft.providers.voice.elevenlabs_rest import (
    LEGACY_VOICE_SUNSET_ISO,
    is_legacy_voice_id,
    validate_voice_id,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_CASES_PATH: Path = Path(__file__).resolve().parent / "persian_golden_cases.json"
_COMBINING_RUN_RE = re.compile(r"[\u064b-\u065f\u0670\u0300-\u036f]+")
_SHEKAR_DIACRITIC_STRIP_RE = re.compile(r"[\u064b-\u065f\u0670]")


@functools.lru_cache(maxsize=1)
def _eval_auth_credentials() -> tuple[str, str, str]:
    """Generate ephemeral Argon2id operator credentials once per process for API evals."""
    operator_secret = f"EvalOp-{secrets.token_hex(8)}!9"
    return operator_secret, hash_password(operator_secret), secrets.token_hex(24)


class _MockShekarNormalizer:
    """Realistic offline mock of shekar.Normalizer's RemoveDiacritics step."""

    def __init__(self) -> None:
        self.calls = 0

    def normalize(self, text: str) -> str:
        self.calls += 1
        return _SHEKAR_DIACRITIC_STRIP_RE.sub("", text)


def _eval_colloquial_zwnj(inp: dict[str, Any], exp: dict[str, Any]) -> tuple[bool, str]:
    text = str(inp["text"])
    tone_id = str(inp.get("tone_id", "conversational_tehrani"))
    normalizer = ShekarNormalizerAdapter(use_shekar=False)
    normalized = normalizer.normalize(text)

    pipeline = PersianTextPipeline(
        normalizer=ShekarNormalizerAdapter(use_shekar=False),
        g2p=PersianG2pTinyAdapter(use_onnx=False),
    )
    disp, tts, report = pipeline.prepare(text, tone_id=tone_id)

    for required in exp.get("required_substrings", []):
        if required not in normalized or required not in disp or required not in tts:
            return False, f"Missing ZWNJ token {required!r} after normalization/pipeline"

    if bool(report.get("zwnj_preserved")) is not bool(exp.get("zwnj_preserved", True)):
        return False, f"Unexpected zwnj_preserved={report.get('zwnj_preserved')!r}"

    return True, ""


def _eval_dual_track(inp: dict[str, Any], exp: dict[str, Any]) -> tuple[bool, str]:
    display_in = str(inp["display_text"])
    tone_id = str(inp.get("tone_id", "conversational_tehrani"))
    pipeline = PersianTextPipeline(
        normalizer=ShekarNormalizerAdapter(use_shekar=False),
        g2p=PersianG2pTinyAdapter(use_onnx=False),
    )
    disp, tts, report = pipeline.prepare(display_in, tone_id=tone_id)

    for token in exp.get("display_must_contain", []):
        if token not in disp:
            return False, f"display_text mutated; missing {token!r} in {disp!r}"

    for phrase in exp.get("tts_must_contain", []):
        if phrase not in tts:
            return False, f"tts_text missing verbalized phrase {phrase!r} in {tts!r}"

    expected_mutated = bool(exp.get("display_mutated_by_verbalizer", False))
    if bool(report.get("display_mutated_by_verbalizer")) is not expected_mutated:
        return False, "display_mutated_by_verbalizer flag mismatch"

    return True, ""


def _eval_tone_register(inp: dict[str, Any], exp: dict[str, Any]) -> tuple[bool, str]:
    c_text = str(inp["colloquial_text"])
    f_text = str(inp["formal_text"])
    c_tone = str(inp["colloquial_tone"])
    f_tone = str(inp["formal_tone"])

    c_on_c = check_tone_register_consistency(c_text, c_tone)
    c_on_f = check_tone_register_consistency(c_text, f_tone)
    f_on_f = check_tone_register_consistency(f_text, f_tone)
    f_on_c = check_tone_register_consistency(f_text, c_tone)

    checks = (
        (bool(c_on_c["consistent"]), bool(exp["colloquial_matches_colloquial"]), "c_on_c"),
        (bool(c_on_f["consistent"]), bool(exp["colloquial_matches_formal"]), "c_on_f"),
        (bool(f_on_f["consistent"]), bool(exp["formal_matches_formal"]), "f_on_f"),
        (bool(f_on_c["consistent"]), bool(exp["formal_matches_colloquial"]), "f_on_c"),
    )
    for actual, expected, label in checks:
        if actual is not expected:
            return False, f"Register consistency mismatch on {label}: got {actual}, want {expected}"

    return True, ""


def _eval_homograph_and_kasra(inp: dict[str, Any], exp: dict[str, Any]) -> tuple[bool, str]:
    g2p = PersianG2pTinyAdapter(use_onnx=False)
    bare_findings = g2p.detect_ambiguous_homographs(str(inp["bare_text"]), high_risk_only=True)
    found_tokens = {str(item["normalized"]) for item in bare_findings}
    expected_tokens = {str(tok) for tok in exp.get("expected_bare_homographs", [])}
    if not expected_tokens.issubset(found_tokens):
        return False, f"Missing homographs: expected {expected_tokens}, got {found_tokens}"

    disambig_findings = g2p.detect_ambiguous_homographs(
        str(inp["disambiguated_text"]),
        high_risk_only=True,
    )
    if len(disambig_findings) != int(exp.get("disambiguated_count", 0)):
        return False, f"Expected 0 bare homographs after diacritics, got {disambig_findings}"

    kasra_res = g2p.preserve_explicit_kasra(str(inp["kasra_text"]))
    if not kasra_res["preserved"]:
        return False, f"Explicit kasra not preserved: {kasra_res}"
    if float(kasra_res["preservation_ratio"]) != float(exp.get("kasra_preservation_ratio", 1.0)):
        return False, f"Kasra ratio mismatch: {kasra_res['preservation_ratio']}"
    if int(kasra_res["output_kasra_count"]) != int(exp.get("expected_kasra_count", 0)):
        return False, f"Kasra count mismatch: {kasra_res['output_kasra_count']}"

    return True, ""


def _eval_triple_safe(inp: dict[str, Any], exp: dict[str, Any]) -> tuple[bool, str]:
    profile = str(inp.get("profile", "triple_safe"))
    safe_area = DEFAULT_SAFE_ZONES.get(profile)
    if safe_area is None:
        return False, f"Unknown safe zone profile {profile!r}"

    exp_area = RectPx.model_validate(exp["safe_area"])
    if safe_area != exp_area:
        return False, f"triple_safe mismatch: got {safe_area}, expected {exp_area}"

    inside_rect = RectPx.model_validate(inp["inside_rect"])
    outside_rect = RectPx.model_validate(inp["outside_rect"])

    inside_ok, inside_violations = check_safe_zone(inside_rect, safe_area, SafeZonePolicy.STRICT)
    outside_ok, outside_violations = check_safe_zone(outside_rect, safe_area, SafeZonePolicy.STRICT)

    if inside_ok is not bool(exp["inside_ok"]) or inside_violations:
        return False, f"Inside rect failed containment: ok={inside_ok}, v={inside_violations}"
    if outside_ok is not bool(exp["outside_ok"]):
        return False, f"Outside rect unexpectedly passed: ok={outside_ok}"

    expected_violations = set(exp.get("outside_violations", []))
    if not expected_violations.issubset(set(outside_violations)):
        return False, f"Expected violations {expected_violations}, got {outside_violations}"

    return True, ""


def _eval_r17_reading_speed(inp: dict[str, Any], exp: dict[str, Any]) -> tuple[bool, str]:
    linter = ProjectLinter()
    fast_spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="eval_r17_fast", title="Eval R17 Fast", lang="fa"),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text=str(inp["fast_display_text"]),
                tts_text=str(inp["fast_display_text"]),
                target_duration_ms=int(inp["fast_duration_ms"]),
            )
        ],
    )
    normal_spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="eval_r17_norm", title="Eval R17 Normal", lang="fa"),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text=str(inp["normal_display_text"]),
                tts_text=str(inp["normal_display_text"]),
                target_duration_ms=int(inp["normal_duration_ms"]),
            )
        ],
    )

    fast_report = linter.lint(fast_spec)
    normal_report = linter.lint(normal_spec)
    rule_id = str(exp.get("fast_triggers_rule", "R17_CAPTION_READING_SPEED"))

    fast_rules = {issue.rule_id for issue in fast_report.issues}
    normal_rules = {issue.rule_id for issue in normal_report.issues}

    if rule_id not in fast_rules:
        return False, f"Expected {rule_id} on fast caption, got {sorted(fast_rules)}"
    if bool(exp.get("normal_triggers_rule", False)) != (rule_id in normal_rules):
        return False, f"Unexpected {rule_id} status on normal caption: {sorted(normal_rules)}"
    if float(fast_report.metrics["max_caption_cps"]) <= float(exp.get("max_cps_fa", 17.0)):
        return False, "Fast caption CPS did not exceed threshold"

    return True, ""


def _eval_uts55_line_break(inp: dict[str, Any], exp: dict[str, Any]) -> tuple[bool, str]:
    for sample in inp.get("spoofed_samples", []):
        sample_str = str(sample)
        blocked = False
        try:
            reject_line_break_spoofing(sample_str)
        except SecurityViolationError:
            blocked = True
        if blocked is not bool(exp.get("spoofed_blocked", True)):
            return False, f"UTS #55 block failed for {sample_str!r}"

    clean = str(inp["clean_zwnj_sample"])
    try:
        passed = reject_line_break_spoofing(clean)
    except SecurityViolationError:
        return False, "Clean ZWNJ sample falsely flagged as spoofed"
    if passed != clean:
        return False, "Clean ZWNJ sample was mutated"
    if bool(exp.get("preserve_zwnj", True)) and ZWNJ not in passed:
        return False, "ZWNJ was stripped from clean sample"

    return True, ""


def _eval_ram_tiered_matting(inp: dict[str, Any], exp: dict[str, Any]) -> tuple[bool, str]:
    provider = CommercialMattingProvider()
    selected_4gb = provider.select_model(
        runtime_profile=str(inp.get("profile_4gb", "4gb_safe")),
        available_ram_gib=float(inp.get("low_ram_gib", 2.0)),
    )
    if selected_4gb["model_id"] != str(exp["default_4gb_model"]):
        return False, f"Expected {exp['default_4gb_model']}, got {selected_4gb['model_id']}"
    if selected_4gb["license"] != str(exp["default_4gb_license"]):
        return False, f"Unexpected license {selected_4gb['license']}"
    if bool(selected_4gb["onnx_cpu_mem_arena"]) is not bool(exp["onnx_cpu_mem_arena"]):
        return False, "onnx_cpu_mem_arena must be False"

    high_ram_model = str(inp.get("high_ram_model", "rmbg-2.0"))
    alias_model = str(inp.get("alias_model", "bria-rmbg-2.0"))
    low_ram_gib = float(inp.get("low_ram_gib", 2.0))
    high_ram_gib = float(inp.get("high_ram_gib", 4.0))
    profile_6gb = str(inp.get("profile_6gb", "6gb_studio"))

    # Technical RAM safety: rmbg-2.0 MUST be rejected when available_ram_gib < 3.5 GiB
    rejected_low = False
    try:
        provider.select_model(
            runtime_profile=profile_6gb,
            requested_model=high_ram_model,
            available_ram_gib=low_ram_gib,
        )
    except ValueError:
        rejected_low = True
    if rejected_low is not bool(exp.get("low_ram_rejected", True)):
        return False, f"Model {high_ram_model!r} was not rejected at {low_ram_gib} GiB RAM"

    # Unrestricted technical safety: unlocked when available_ram_gib >= 3.5 GiB (no license block)
    selected_high = provider.select_model(
        runtime_profile=profile_6gb,
        requested_model=high_ram_model,
        available_ram_gib=high_ram_gib,
    )
    if selected_high["model_id"] != str(exp.get("high_ram_model_id", "rmbg-2.0")):
        return False, f"Expected {exp.get('high_ram_model_id')}, got {selected_high['model_id']}"
    if bool(selected_high["onnx_cpu_mem_arena"]) is not False:
        return False, "rmbg-2.0 onnx_cpu_mem_arena must be False"

    # Alias bria-rmbg-2.0 normalizes seamlessly to rmbg-2.0
    selected_alias = provider.select_model(
        runtime_profile=profile_6gb,
        requested_model=alias_model,
        available_ram_gib=high_ram_gib,
    )
    if selected_alias["model_id"] != str(exp.get("alias_normalized_to", "rmbg-2.0")):
        return False, f"Alias {alias_model!r} resolved to {selected_alias['model_id']!r}"

    return True, ""


def _eval_tiered_offline_aligners(inp: dict[str, Any], exp: dict[str, Any]) -> tuple[bool, str]:
    whisper = FasterWhisperStableTsAligner()
    sample_text = str(inp.get("sample_text", "سلام دنیا"))
    # Split display tokens on ASCII whitespace (preserving NBSP inside a single display token),
    # while generating distinct spoken sub-token spans and deriving expected display spans.
    display_tokens = [tok for tok in re.split(r"[ \t\r\n]+", sample_text.strip()) if tok]
    spoken_spans: list[tuple[int, int]] = []
    expected_display_spans: list[tuple[int, int]] = []
    sub_idx = 0
    for disp_tok in display_tokens:
        sub_tokens = [s for s in disp_tok.split() if s] or [disp_tok]
        first_start = 110 + sub_idx * 430
        last_end = first_start
        for _ in sub_tokens:
            s_ms = 110 + sub_idx * 430
            e_ms = 390 + sub_idx * 430
            spoken_spans.append((s_ms, e_ms))
            last_end = e_ms
            sub_idx += 1
        expected_display_spans.append((first_start, last_end))

    worker_invocations: list[list[str]] = []
    expected_total_ms = (spoken_spans[-1][1] + 90) if spoken_spans else 1000

    def _fake_mms_worker(
        cmd: list[str], **_kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        worker_invocations.append(list(cmd))
        out_path = Path(cmd[cmd.index("--output") + 1])
        transcript_path = Path(cmd[cmd.index("--transcript") + 1])
        spoken_tokens = [tok for tok in transcript_path.read_text(encoding="utf-8").split() if tok]
        payload = {
            "ok": True,
            "source_aligner": "mms_q8_onnx",
            "total_duration_ms": expected_total_ms,
            "words": [
                {
                    "word": tok,
                    "start_ms": spoken_spans[idx][0],
                    "end_ms": spoken_spans[idx][1],
                }
                for idx, tok in enumerate(spoken_tokens)
            ],
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=json.dumps(payload, ensure_ascii=False), stderr=""
        )

    with tempfile.TemporaryDirectory(prefix="eval_mms_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        wav_path = tmp_root / "sample.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            n_samples = max(16000, round(16000 * (expected_total_ms / 1000.0)))
            wf.writeframes(struct.pack(f"<{n_samples}h", *([0] * n_samples)))
        fake_weights = tmp_root / "model.q8.onnx"
        fake_weights.write_bytes(b"FAKE_MMS_WEIGHTS")

        mms = MmsOnnxQ8Aligner(model_path=fake_weights, subprocess_runner=_fake_mms_worker)
        if mms.manifest.id != str(exp.get("mms_id", "mms_q8_onnx")):
            return False, f"Unexpected mms id: {mms.manifest.id}"
        if mms.manifest.enabled is not bool(exp.get("mms_enabled", True)):
            return (
                False,
                f"Expected mms enabled={exp.get('mms_enabled')}, got {mms.manifest.enabled}",
            )
        mms_hc = mms.healthcheck()
        if bool(mms_hc.get("requires_subprocess")) is not bool(
            exp.get("mms_requires_subprocess", True)
        ):
            return False, f"Unexpected mms requires_subprocess: {mms_hc}"
        if bool(mms_hc.get("worker_available")) is not bool(
            exp.get("mms_worker_available", True)
        ):
            return False, f"Unexpected mms worker_available: {mms_hc}"

        try:
            mms_tl: WordTimelineV1 = mms.align(wav_path, sample_text)
        except PermissionError as exc:
            return False, f"MmsOnnxQ8Aligner.align unexpectedly raised PermissionError: {exc}"
        if len(worker_invocations) != 1:
            return (
                False,
                f"Expected MMS aligner to invoke worker once, got {len(worker_invocations)}",
            )
        if mms_tl.source_aligner != mms.manifest.id or not mms_tl.words:
            return False, f"MmsOnnxQ8Aligner failed to produce WordTimelineV1: {mms_tl}"
        actual_spans = [(w.start_ms, w.end_ms) for w in mms_tl.words]
        if actual_spans != expected_display_spans:
            return (
                False,
                f"MMS timestamps mismatch: expected {expected_display_spans}, got {actual_spans}",
            )

        # Separate estimated-timing fallback case when model weights are absent
        mms_no_weights = MmsOnnxQ8Aligner(model_path=tmp_root / "missing.onnx")
        fallback_tl = mms_no_weights.align(wav_path, sample_text)
        expected_fb = f"{mms.manifest.id}:drift_fallback"
        if fallback_tl.source_aligner != expected_fb or not fallback_tl.words:
            return False, f"Expected labeled MMS fallback timeline, got {fallback_tl}"

    whisper_hc = whisper.healthcheck()
    if whisper.manifest.id != str(exp["whisper_id"]):
        return False, f"Unexpected whisper id: {whisper.manifest.id}"
    if whisper_hc["license"] != str(exp["whisper_license"]):
        return False, f"Unexpected whisper license: {whisper_hc['license']}"
    if bool(whisper_hc["commercial_safe"]) is not bool(exp["whisper_commercial_safe"]):
        return False, "Expected faster_whisper_stable_ts commercial_safe=True"

    timeline = whisper.align(Path("sample.wav"), sample_text)
    if timeline.source_aligner != str(exp["whisper_id"]) or not timeline.words:
        return False, "FasterWhisperStableTsAligner failed to produce valid WordTimelineV1"

    return True, ""


def _eval_elevenlabs_legacy_voice(inp: dict[str, Any], exp: dict[str, Any]) -> tuple[bool, str]:
    legacy_id = str(inp["legacy_voice_id"])
    modern_id = str(inp["modern_voice_id"])

    if is_legacy_voice_id(legacy_id) is not bool(exp["legacy_detected"]):
        return False, f"is_legacy_voice_id mismatch for {legacy_id!r}"

    blocked = False
    error_msg = ""
    try:
        validate_voice_id(legacy_id)
    except ValueError as exc:
        blocked = True
        error_msg = str(exc)

    if blocked is not bool(exp["legacy_blocked_default"]):
        return False, f"Legacy voice {legacy_id!r} was not blocked by default"

    sunset_prefix = str(exp.get("sunset_date_prefix", "2026-12-31"))
    if sunset_prefix not in LEGACY_VOICE_SUNSET_ISO or sunset_prefix not in error_msg:
        return False, f"Legacy sunset date {sunset_prefix!r} missing in guard error"

    modern_res = validate_voice_id(modern_id)
    if bool(modern_res.get("valid")) is not bool(exp["modern_valid"]) or modern_res["is_legacy"]:
        return False, f"Modern voice validation failed: {modern_res}"

    return True, ""


def _eval_crosswalk_1_to_n_no_dup(inp: dict[str, Any], exp: dict[str, Any]) -> tuple[bool, str]:
    display_text = str(inp["display_text"])
    tts_text = str(inp["tts_text"])
    chars = list(tts_text)
    raw_alignment = {
        "characters": chars,
        "character_start_times_seconds": [i * 0.05 for i in range(len(chars))],
        "character_end_times_seconds": [(i + 1) * 0.05 for i in range(len(chars))],
    }
    aligner = ElevenLabsNativeAligner()
    timeline = aligner.align(Path("eval_case_11.wav"), display_text, raw_alignment=raw_alignment)

    expected_words = [str(w) for w in exp.get("expected_display_words", [])]
    actual_words = [w.display_word for w in timeline.words]
    if len(timeline.words) != int(exp.get("expected_count", len(expected_words))):
        expected_n = exp.get("expected_count")
        return False, f"Expected {expected_n} words, got {len(timeline.words)}: {actual_words}"
    if actual_words != expected_words:
        return False, f"Display words mismatch: got {actual_words}, expected {expected_words}"

    if bool(exp.get("monotonic", True)):
        prev_end = 0
        for item in timeline.words:
            if item.start_ms < prev_end or item.end_ms < item.start_ms:
                return False, f"Non-monotonic word timing: {item}"
            prev_end = item.end_ms

    return True, ""


def _eval_scribe_wer_cer_persian_norm(
    inp: dict[str, Any], exp: dict[str, Any]
) -> tuple[bool, str]:
    zwnj_res = compute_persian_wer(str(inp["zwnj_reference"]), str(inp["zwnj_hypothesis"]))
    if float(zwnj_res["wer_normalized"]) != float(exp.get("zwnj_wer_normalized", 0.0)):
        return False, f"ZWNJ/space wer_normalized mismatch: {zwnj_res}"
    if float(zwnj_res["cer"]) != float(exp.get("zwnj_cer", 0.0)):
        return False, f"ZWNJ/space cer mismatch: {zwnj_res}"

    digit_res = compute_persian_wer(str(inp["digit_reference"]), str(inp["digit_hypothesis"]))
    if float(digit_res["wer_normalized"]) != float(exp.get("digit_wer_normalized", 0.0)):
        return False, f"Digit-vs-word wer_normalized mismatch: {digit_res}"
    if float(digit_res["cer"]) != float(exp.get("digit_cer", 0.0)):
        return False, f"Digit-vs-word cer mismatch: {digit_res}"

    dropped_res = compute_persian_wer(str(inp["zwnj_reference"]), str(inp["dropped_hypothesis"]))
    min_wer = float(exp.get("dropped_min_wer_normalized", 0.2))
    if float(dropped_res["wer_normalized"]) < min_wer or float(dropped_res["cer"]) <= 0.0:
        return False, f"Dropped word failed to penalize ASR score: {dropped_res}"

    return True, ""


def _eval_atempo_timeline_sync(inp: dict[str, Any], exp: dict[str, Any]) -> tuple[bool, str]:
    total_ms = int(inp["total_duration_ms"])
    post_atempo = float(inp["post_atempo"])
    raw_words = [WordTiming.model_validate(item) for item in inp.get("words", [])]
    timeline = WordTimelineV1(
        source_aligner="eval_synth",
        total_duration_ms=total_ms,
        words=raw_words,
    )
    rescaled = _rescale_word_timeline_for_atempo(timeline, post_atempo)

    expected_total = int(exp["expected_total_duration_ms"])
    max_drift = int(exp.get("max_drift_ms", 15))
    if abs(rescaled.total_duration_ms - expected_total) > max_drift:
        return (
            False,
            f"Rescaled duration {rescaled.total_duration_ms} drifted beyond +/-{max_drift}ms "
            f"of {expected_total}",
        )
    if rescaled.total_duration_ms != expected_total:
        return False, f"Expected exact {expected_total}ms, got {rescaled.total_duration_ms}ms"

    prev_end = 0
    for orig, scaled in zip(raw_words, rescaled.words, strict=True):
        if scaled.start_ms < prev_end or scaled.end_ms < scaled.start_ms:
            return False, f"Non-monotonic rescaled timing: {scaled}"
        if abs(scaled.start_ms - (orig.start_ms / post_atempo)) > max_drift:
            return False, f"Start drift exceeded +/-{max_drift}ms: {scaled}"
        if abs(scaled.end_ms - (orig.end_ms / post_atempo)) > max_drift:
            return False, f"End drift exceeded +/-{max_drift}ms: {scaled}"
        prev_end = scaled.end_ms

    return True, ""


def _eval_shekar_diacritic_protection(
    inp: dict[str, Any], exp: dict[str, Any]
) -> tuple[bool, str]:
    text = str(inp["text"])
    adapter = ShekarNormalizerAdapter(use_shekar=False)
    mock_shekar = _MockShekarNormalizer()
    adapter._shekar_normalizer = mock_shekar
    adapter.backend = "shekar"

    normalized = adapter.normalize(text)

    min_calls = int(exp.get("mock_called_min", 1))
    if mock_shekar.calls < min_calls:
        return False, f"Injected Shekar mock was not invoked (calls={mock_shekar.calls})"

    for required in exp.get("required_substrings", []):
        req_str = str(required)
        if req_str not in normalized:
            return False, f"Legitimate diacritic token {req_str!r} stripped in {normalized!r}"

    for forbidden in exp.get("forbidden_substrings", []):
        forb_str = str(forbidden)
        if forb_str in normalized:
            return False, f"Uncapped combining run {forb_str!r} survived in {normalized!r}"

    max_run = int(exp.get("max_combining_run", 2))
    longest_run = max(
        (len(m.group(0)) for m in _COMBINING_RUN_RE.finditer(normalized)),
        default=0,
    )
    if longest_run > max_run:
        return (
            False,
            f"Combining mark run length {longest_run} exceeded max {max_run} in {normalized!r}",
        )

    return True, ""


def _snapshot_revocation_store() -> Any:
    """Read the current process-wide revocation store under its lock."""
    with security_mod._REVOKED_TOKENS_LOCK:
        return security_mod._REVOCATION_STORE


def _has_uts55_field_error(detail: Any, field_name: str) -> bool:
    """Return True when a 422 JSON detail identifies both `field_name` and a UTS #55 error."""
    markers = ("uts #55", "line-break", "line break", "spoof", "u+2028", "u+2029", "u+0085")
    if isinstance(detail, list):
        for entry in detail:
            if not isinstance(entry, dict):
                continue
            loc_parts = [str(part) for part in entry.get("loc", [])]
            msg = str(entry.get("msg", "")).lower()
            if field_name in loc_parts and any(marker in msg for marker in markers):
                return True
        return False
    detail_str = str(detail).lower()
    return field_name.lower() in detail_str and any(marker in detail_str for marker in markers)


def _eval_api_put_project_uts55_spoofing(
    inp: dict[str, Any], exp: dict[str, Any]
) -> tuple[bool, str]:
    project_id = str(inp["project_id"])
    title = str(inp.get("title", "تست امنیتی"))
    spoofed_display = str(inp["spoofed_display_text"])
    spoofed_tts = str(inp["spoofed_tts_text"])
    clean_text = str(inp.get("clean_text", "سلام دنیا این متن امن است"))
    allowed_codes = {int(c) for c in exp.get("allowed_status_codes", [422, 200])}
    forbidden_chars = [str(c) for c in exp.get("forbidden_codepoints", ["\u2028", "\u2029"])]

    operator_secret, password_hash, session_secret = _eval_auth_credentials()

    with tempfile.TemporaryDirectory(prefix="persiancraft_eval_uts55_") as tmp_dir:
        root = Path(tmp_dir)
        settings = Settings(
            env="test",
            data_dir=root / "data",
            assets_dir=root / "assets",
            backups_dir=root / "backups",
            runtime_profile="6gb_studio",
            auth_disabled_in_tests=False,
            admin_username="admin",
            admin_password_hash=password_hash,
            session_secret=SecretStr(session_secret),
            synthesis_kill_switch=False,
            min_free_disk_gib=0.01,
            min_free_ram_mib=1,
        )
        app = create_app(settings)
        prev_revocation_store = _snapshot_revocation_store()
        container: Any = None
        try:
            with TestClient(app) as client:
                try:
                    container = getattr(app.state, "container", None)
                    login_resp = client.post(
                        "/api/v1/auth/login",
                        json={"username": "admin", "password": operator_secret},
                    )
                    if login_resp.status_code != 200:
                        return False, f"Operator login failed with status {login_resp.status_code}"

                    csrf_token = str(login_resp.json().get("csrf_token") or "")
                    session_cookie = client.cookies.get("persiancraft_session")
                    if not csrf_token or not session_cookie:
                        return False, "Operator login did not yield CSRF token and session cookie"

                    probes = (
                        ("display_text", f"{project_id[:58]}_disp", spoofed_display, clean_text),
                        ("tts_text", f"{project_id[:59]}_tts", clean_text, spoofed_tts),
                    )
                    for field_name, probe_id, display_val, tts_val in probes:
                        payload = {
                            "schema_version": "1.0",
                            "project_meta": {
                                "id": probe_id,
                                "title": title,
                                "lang": "fa",
                            },
                            "beats": [
                                {
                                    "id": "b0",
                                    "index": 0,
                                    "is_hook": True,
                                    "display_text": display_val,
                                    "tts_text": tts_val,
                                    "target_duration_ms": 2500,
                                    "visual_mode": "vector_motion",
                                }
                            ],
                        }
                        put_resp = client.put(
                            f"/api/v1/projects/{probe_id}",
                            json=payload,
                            headers={"X-CSRF-Token": csrf_token},
                        )
                        if put_resp.status_code not in allowed_codes:
                            return (
                                False,
                                f"PUT /api/v1/projects/{probe_id} ({field_name}) returned "
                                f"{put_resp.status_code}, expected one of {sorted(allowed_codes)}",
                            )

                        persisted = (
                            container.db.get_project(probe_id) if container is not None else None
                        )
                        if put_resp.status_code == 422:
                            if persisted is not None:
                                return (
                                    False,
                                    f"Rejected 422 payload ({field_name}) unexpectedly persisted",
                                )
                            try:
                                body = put_resp.json()
                            except ValueError as exc:
                                return (
                                    False,
                                    f"422 response ({field_name}) was not valid JSON: {exc}",
                                )
                            detail = body.get("detail") if isinstance(body, dict) else body
                            if not _has_uts55_field_error(detail, field_name):
                                return (
                                    False,
                                    f"422 error detail did not identify spoofed field "
                                    f"{field_name!r} and line-break/UTS #55 violation: {detail!r}",
                                )
                        else:
                            if persisted is None:
                                return (
                                    False,
                                    f"Accepted 200 payload ({field_name}) missing from SQLite",
                                )
                            spec_json = str(persisted["spec_json"])
                            decoded_str = json.dumps(json.loads(spec_json), ensure_ascii=False)
                            for ch in forbidden_chars:
                                if ch in spec_json or ch in decoded_str:
                                    return (
                                        False,
                                        f"Persisted spec_json ({field_name}) leaked UTS #55 "
                                        f"char {ch!r}",
                                    )
                finally:
                    set_revocation_store(prev_revocation_store)
        finally:
            set_revocation_store(prev_revocation_store)
            if container is not None:
                close_all = getattr(container.db, "close_all", None)
                if callable(close_all):
                    close_all()
                http_client = getattr(container, "http_client", None)
                if http_client is not None and not getattr(http_client, "is_closed", True):
                    asyncio.run(container.aclose())

    return True, ""


def _eval_concurrent_credit_ledger_reserve(
    inp: dict[str, Any], exp: dict[str, Any]
) -> tuple[bool, str]:
    daily_cap = int(inp.get("daily_cap", 1000))
    max_credits_per_job = int(inp.get("max_credits_per_job", 5000))
    max_chars_per_request = int(inp.get("max_chars_per_request", 2500))
    reservation_cost = int(inp.get("reservation_cost", 300))
    char_count = int(inp.get("char_count", 100))
    num_threads = int(inp.get("num_threads", 8))

    if "max_succeeded" in exp:
        max_succeeded = int(exp["max_succeeded"])
    elif reservation_cost == 0:
        max_succeeded = num_threads
    else:
        max_succeeded = min(num_threads, daily_cap // reservation_cost)
    expected_rejected = int(exp.get("expected_rejected", num_threads - max_succeeded))
    max_daily = int(exp.get("max_daily_spent_or_reserved", daily_cap))

    with tempfile.TemporaryDirectory(prefix="persiancraft_eval_ledger_") as tmp_dir:
        root = Path(tmp_dir)
        settings = Settings(
            env="test",
            data_dir=root / "data",
            assets_dir=root / "assets",
            backups_dir=root / "backups",
            max_chars_per_request=max_chars_per_request,
            daily_credit_cap=daily_cap,
            max_credits_per_job=max_credits_per_job,
            synthesis_kill_switch=False,
            auth_disabled_in_tests=True,
            min_free_disk_gib=0.01,
            min_free_ram_mib=1,
        )
        db = Database(settings.resolved_db_path())
        try:
            ledger = CreditLedger(db, settings)
            barrier = threading.Barrier(num_threads)
            lock = threading.Lock()
            succeeded: list[str] = []
            rejected: list[str] = []
            unexpected: list[str] = []

            def _worker(worker_idx: int) -> None:
                try:
                    barrier.wait(timeout=5.0)
                    res_id = ledger.reserve(
                        project_id=f"eval_race_proj_{worker_idx}",
                        block_hash=f"eval_race_blk_{worker_idx}",
                        provider="elevenlabs_rest",
                        model_id="eleven_v4_turbo",
                        est_credits=reservation_cost,
                        char_count=char_count,
                    )
                    with lock:
                        succeeded.append(res_id)
                except CreditGovernorError as exc:
                    with lock:
                        rejected.append(str(exc))
                except Exception as exc:
                    with lock:
                        unexpected.append(
                            f"worker {worker_idx}: {type(exc).__name__}: {exc}"
                        )

            threads = [
                threading.Thread(target=_worker, args=(idx,), daemon=True)
                for idx in range(num_threads)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=10.0)

            if any(thread.is_alive() for thread in threads):
                return False, "Concurrent ledger worker thread timed out"
            if unexpected:
                return False, f"Unexpected worker errors: {unexpected}"
            if not (0 <= len(succeeded) <= max_succeeded):
                return (
                    False,
                    f"Expected 0..{max_succeeded} succeeded reservations, got {len(succeeded)}",
                )
            if len(rejected) != expected_rejected or len(succeeded) + len(rejected) != num_threads:
                return (
                    False,
                    f"Expected {expected_rejected} CreditGovernorError rejections, "
                    f"got {len(rejected)} (succeeded={len(succeeded)})",
                )

            daily_total = ledger.daily_spent_or_reserved()
            expected_total = len(succeeded) * reservation_cost
            if daily_total > max_daily or daily_total != expected_total:
                return (
                    False,
                    f"Daily overspend or accounting mismatch: daily_total={daily_total}, "
                    f"expected={expected_total}, cap={max_daily}",
                )
        finally:
            db.close_all()

    return True, ""


def _eval_cancelled_error_credit_release(
    inp: dict[str, Any], exp: dict[str, Any]
) -> tuple[bool, str]:
    project_id = str(inp.get("project_id", "eval_cancel_proj"))
    display_text = str(inp["display_text"])
    tts_text = str(inp["tts_text"])
    expected_max_credits = int(inp.get("expected_max_credits", 500))
    max_chars_per_request = int(inp.get("max_chars_per_request", 2500))
    max_credits_per_job = int(inp.get("max_credits_per_job", max(5000, expected_max_credits)))
    daily_credit_cap = int(inp.get("daily_credit_cap", max(15000, expected_max_credits)))

    with tempfile.TemporaryDirectory(prefix="persiancraft_eval_cancel_") as tmp_dir:
        root = Path(tmp_dir)
        settings = Settings(
            env="test",
            data_dir=root / "data",
            assets_dir=root / "assets",
            backups_dir=root / "backups",
            runtime_profile="6gb_studio",
            max_chars_per_request=max_chars_per_request,
            max_credits_per_job=max_credits_per_job,
            daily_credit_cap=daily_credit_cap,
            synthesis_kill_switch=False,
            auth_disabled_in_tests=True,
            min_free_disk_gib=0.01,
            min_free_ram_mib=1,
        )

        async def _run_cancel_flow() -> tuple[bool, str]:
            prev_revocation_store = _snapshot_revocation_store()
            container: Any = None
            runner_task: asyncio.Task[Any] | None = None
            synth_wait_task: asyncio.Task[bool] | None = None
            try:
                container = build_container(settings)
                spec = ProjectSpecV1(
                    project_meta=ProjectMeta(
                        id=project_id,
                        title="تست لغو رزرو اعتبار",
                        lang="fa",
                    ),
                    beats=[
                        BeatSpec(
                            id="b0",
                            index=0,
                            is_hook=True,
                            display_text=display_text,
                            tts_text=tts_text,
                            target_duration_ms=2500,
                            visual_mode="vector_motion",
                        )
                    ],
                    audio_config=AudioConfigSpec(
                        voice_provider="elevenlabs_rest",
                        voice_id="inf_persian_clone_01",
                        model_id="eleven_v4_turbo",
                    ),
                )
                container.db.upsert_project(
                    project_id=spec.project_meta.id,
                    title=spec.project_meta.title,
                    status=spec.project_meta.status.value,
                    spec_json=spec.model_dump_json(),
                )

                runner = ModularPipelineRunner(container)
                synth_started = asyncio.Event()
                hold_until_cancelled = asyncio.Event()
                dispatched_text = tts_text

                async def _blocking_synth(block: Any) -> bytes:
                    nonlocal dispatched_text
                    block_text = getattr(block, "combined_tts_text", None)
                    if not isinstance(block_text, str):
                        block_text = getattr(block, "tts_text", None)
                    if isinstance(block_text, str):
                        dispatched_text = block_text
                    synth_started.set()
                    await hold_until_cancelled.wait()
                    return b""

                runner_task = asyncio.create_task(
                    runner.run(
                        project_id,
                        PipelineRunOptions(
                            dry_run=False,
                            expected_max_credits=expected_max_credits,
                        ),
                        synthesizer=_blocking_synth,
                    )
                )
                synth_wait_task = asyncio.create_task(synth_started.wait())
                done, _pending = await asyncio.wait(
                    {synth_wait_task, runner_task},
                    timeout=5.0,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not synth_wait_task.done():
                    synth_wait_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await synth_wait_task

                if runner_task in done:
                    if runner_task.cancelled():
                        return False, "runner.run() was cancelled before synthesis started"
                    exc = runner_task.exception()
                    if exc is not None:
                        return (
                            False,
                            f"runner.run() failed before synthesis started: "
                            f"{type(exc).__name__}: {exc}",
                        )
                    return (
                        False,
                        f"runner.run() exited before synthesis started: {runner_task.result()!r}",
                    )
                if synth_wait_task not in done:
                    return False, "Timed out waiting for synthesis to start"

                with container.db.read_connection() as conn:
                    row_before = conn.execute(
                        "SELECT COUNT(*) AS cnt FROM credit_ledger WHERE status = 'RESERVED'"
                    ).fetchone()
                    reserved_before = int(row_before["cnt"]) if row_before else 0

                min_before = int(exp.get("min_reserved_before_cancel", 1))
                if reserved_before < min_before:
                    return (
                        False,
                        f"Expected >= {min_before} active RESERVED row before cancel, "
                        f"got {reserved_before}",
                    )

                runner_task.cancel()
                cancelled_propagated = False
                try:
                    await runner_task
                except asyncio.CancelledError:
                    cancelled_propagated = True

                if cancelled_propagated is not bool(exp.get("cancelled_propagated", True)):
                    return False, "CancelledError did not propagate out of runner.run()"

                with container.db.read_connection() as conn:
                    row_res = conn.execute(
                        "SELECT COUNT(*) AS cnt FROM credit_ledger WHERE status = 'RESERVED'"
                    ).fetchone()
                    row_unk = conn.execute(
                        "SELECT COUNT(*) AS cnt FROM credit_ledger WHERE status = 'UNKNOWN_OUTCOME'"
                    ).fetchone()
                    row_rel = conn.execute(
                        "SELECT COUNT(*) AS cnt FROM credit_ledger WHERE status = 'RELEASED'"
                    ).fetchone()
                    reserved_after = int(row_res["cnt"]) if row_res else 0
                    unknown_after = int(row_unk["cnt"]) if row_unk else 0
                    released_after = int(row_rel["cnt"]) if row_rel else 0

                est_credits = estimate_tts_credits(
                    dispatched_text, "eleven_v4_turbo"
                )
                daily_after = container.ledger.daily_spent_or_reserved()
                if reserved_after != int(exp.get("reserved_after_cancel", 0)):
                    return (
                        False,
                        f"Leaked RESERVED rows after cancellation: {reserved_after}",
                    )
                min_unknown = int(exp.get("min_unknown_outcome_after_cancel", 1))
                if unknown_after < min_unknown:
                    return (
                        False,
                        f"Expected >= {min_unknown} UNKNOWN_OUTCOME row after post-dispatch "
                        f"cancellation, got {unknown_after}",
                    )
                expected_released = int(exp.get("released_after_cancel", 0))
                if released_after != expected_released:
                    return (
                        False,
                        f"Expected {expected_released} RELEASED rows after post-dispatch "
                        f"cancellation, got {released_after}",
                    )
                min_daily = max(est_credits, int(exp.get("min_daily_spent_after_cancel", 0)))
                if daily_after < min_daily:
                    return (
                        False,
                        f"Expected conservative daily_spent_or_reserved >= {min_daily} "
                        f"after post-dispatch cancel, got {daily_after}",
                    )

                return True, ""
            finally:
                if synth_wait_task is not None and not synth_wait_task.done():
                    synth_wait_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await synth_wait_task
                if runner_task is not None and not runner_task.done():
                    runner_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await runner_task
                set_revocation_store(prev_revocation_store)
                if container is not None:
                    await container.aclose()

        return asyncio.run(_run_cancel_flow())


def _eval_offline_aligner_real_wav_file(
    inp: dict[str, Any], exp: dict[str, Any]
) -> tuple[bool, str]:
    sample_rate = int(inp.get("sample_rate_hz", 16000))
    num_samples = int(inp.get("num_samples", 28800))
    display_text = str(inp["display_text"])
    tts_text = str(inp["tts_text"])

    wav_duration_ms = round(num_samples * 1000 / sample_rate)
    expected_duration_ms = int(exp.get("expected_duration_ms", wav_duration_ms))
    tolerance_ms = int(exp.get("duration_tolerance_ms", 50))
    expected_display_words = [str(w) for w in exp.get("expected_display_words", [])]
    expected_num_tok = str(exp.get("expected_number_token", "۵۰"))
    expected_spoken_num = str(exp.get("expected_spoken_number", "پنجاه"))

    with tempfile.TemporaryDirectory(prefix="persiancraft_eval_wav_") as tmp_dir:
        wav_path = Path(tmp_dir) / "persian_beat_16k_mono.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(b"\x00\x00" * num_samples)

        aligner = FasterWhisperStableTsAligner()

        # 1. Pure offline fallback probing real WAV duration (no binary, no raw_alignment).
        fallback_tl = aligner.align(wav_path, display_text)
        if abs(fallback_tl.total_duration_ms - expected_duration_ms) > tolerance_ms:
            return (
                False,
                f"Fallback WAV duration {fallback_tl.total_duration_ms}ms drifted beyond "
                f"+/-{tolerance_ms}ms of {expected_duration_ms}ms",
            )

        # 2. Offline dual-track alignment probing real WAV duration (no duration metadata).
        tts_tokens = [tok for tok in tts_text.split() if tok]
        speech_span_sec = int(wav_duration_ms * 0.85) / 1000.0
        step_sec = speech_span_sec / max(1, len(tts_tokens))
        raw_alignment = {
            "segments": [
                {
                    "words": [
                        {
                            "word": tok,
                            "start": round(idx * step_sec, 4),
                            "end": round((idx + 1) * step_sec, 4),
                        }
                        for idx, tok in enumerate(tts_tokens)
                    ]
                }
            ]
        }
        dual_tl = aligner.align(wav_path, display_text, raw_alignment=raw_alignment)

        for label, timeline in (("fallback", fallback_tl), ("dual_track", dual_tl)):
            if abs(timeline.total_duration_ms - expected_duration_ms) > tolerance_ms:
                return (
                    False,
                    f"{label} total_duration_ms={timeline.total_duration_ms} drifted beyond "
                    f"+/-{tolerance_ms}ms of {expected_duration_ms}ms",
                )
            prev_end = 0
            for item in timeline.words:
                if item.start_ms < prev_end or item.end_ms < item.start_ms:
                    return False, f"Non-monotonic {label} word timing: {item}"
                prev_end = item.end_ms

            actual_words = [w.display_word for w in timeline.words]
            if actual_words != expected_display_words:
                return (
                    False,
                    f"{label} display words mismatch: got {actual_words}, "
                    f"expected {expected_display_words}",
                )
            joined = " ".join(actual_words)
            if f"{expected_num_tok} {expected_num_tok}" in joined:
                return False, f"Duplicated display token in {label}: {joined!r}"

        num_entries = [
            entry
            for entry in dual_tl.token_crosswalk
            if entry.get("display_token") == expected_num_tok
        ]
        if len(num_entries) != 1:
            return (
                False,
                f"Expected 1 crosswalk entry for {expected_num_tok!r}, got {num_entries}",
            )
        mapped_tts = [str(tok) for tok in num_entries[0].get("tts_tokens", [])]
        if expected_spoken_num not in mapped_tts:
            return (
                False,
                f"Crosswalk for {expected_num_tok!r} missed {expected_spoken_num!r}: "
                f"{num_entries[0]}",
            )

    return True, ""


def _eval_bold_outline_rtl_ass_no_backplate(
    inp: dict[str, Any], exp: dict[str, Any]
) -> tuple[bool, str]:
    style_pack_id = str(inp.get("style_pack_id", "cutaway_studio"))
    pack_path = REPO_ROOT / "config" / "style_packs" / f"{style_pack_id}.json"
    if not pack_path.is_file():
        return False, f"Style pack not found: {pack_path}"

    theme_pack = json.loads(pack_path.read_text(encoding="utf-8"))
    caption_style = str((theme_pack.get("captions") or {}).get("style") or "")
    expected_style = str(exp.get("caption_style", "bold_outline"))
    if caption_style != expected_style:
        return False, f"Expected captions.style={expected_style!r}, got {caption_style!r}"

    raw_tokens = inp.get("tokens", [])
    words: list[WordTiming] = []
    t_ms = 0
    for item in raw_tokens:
        tok = str(item["word"])
        beat_id = str(item.get("beat_id", "b1"))
        words.append(
            WordTiming(
                word=tok,
                display_word=tok,
                start_ms=t_ms,
                end_ms=t_ms + 300,
                beat_id=beat_id,
            )
        )
        t_ms += 300

    timeline = WordTimelineV1(
        source_aligner="eval_case_19",
        total_duration_ms=max(300, t_ms),
        words=words,
    )
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(
            id="eval_case_19_ass",
            title="آزمون زیرنویس بولد",
            lang="fa",
            aspect_ratio="9:16",
            safe_zone_profile="triple_safe",
            style_pack_id=style_pack_id,
        ),
        beats=[
            BeatSpec(
                id="b1",
                index=0,
                is_hook=True,
                display_text="فشار 35,000 PSI",
                tts_text="فشار سی و پنج هزار پی اس آی",
            ),
            BeatSpec(
                id="b2",
                index=1,
                display_text="در <1 ms",
                tts_text="در کمتر از یک میلی ثانیه",
            ),
        ],
    )
    graph = CompositionGraphBuilder().compile(
        spec, safe_zones_path=REPO_ROOT / "config" / "safe_zones.json"
    )
    ass_text = build_ass_subtitles(timeline, graph, theme_pack=theme_pack)

    if bool(exp.get("forbid_backplate", True)) and "BackPlate" in ass_text:
        return False, "bold_outline ASS unexpectedly emitted BackPlate style/dialogue"

    default_styles = [
        line for line in ass_text.splitlines() if line.startswith("Style: Default,")
    ]
    if len(default_styles) != 1:
        return False, f"Expected 1 Style: Default line, found {len(default_styles)}"

    fields = default_styles[0][len("Style: ") :].split(",")
    if len(fields) < 18:
        return False, f"Malformed Style: Default line: {default_styles[0]!r}"
    actual_back = fields[6]
    actual_border = fields[15]
    actual_outline = fields[16]
    actual_shadow = fields[17]
    if (
        actual_back != str(exp.get("back_colour", "&H80000000"))
        or actual_border != str(exp.get("border_style", "1"))
        or actual_outline != str(exp.get("outline", "6"))
        or actual_shadow != str(exp.get("shadow", "3"))
    ):
        return (
            False,
            f"Style: Default mismatch: BackColour={actual_back}, BorderStyle={actual_border}, "
            f"Outline={actual_outline}, Shadow={actual_shadow}",
        )

    dialogues = [line for line in ass_text.splitlines() if line.startswith("Dialogue: 1,")]
    if not dialogues:
        return False, "No Dialogue: 1 lines emitted for bold_outline ASS"

    leading_tag = str(exp.get("leading_tag", "{\\blur0.8}"))
    payloads: list[str] = []
    for dline in dialogues:
        payload = dline.rsplit(",,", 1)[1]
        payloads.append(payload)
        if not payload.startswith(leading_tag):
            return False, f"Dialogue missing leading {leading_tag!r}: {payload!r}"
        body = payload[len(leading_tag) :]
        if "{" in body or "}" in body:
            return False, f"Mid-line ASS override tag leaked in RTL dialogue: {payload!r}"
        if not (body.startswith("\u202b") and body.endswith("\u202c")):
            return False, f"RTL dialogue missing RLE/PDF wrapper: {payload!r}"

    joined_payloads = "\n".join(payloads)
    for si_span in exp.get("required_si_spans", []):
        span_str = str(si_span)
        if span_str not in joined_payloads:
            return False, f"Missing unmirrored LRE+LRM SI span {span_str!r} in ASS output"

    return True, ""


def _extract_flag_value(args: list[str], flag: str) -> str | None:
    for idx, token in enumerate(args[:-1]):
        if token == flag:
            return args[idx + 1]
    return None


def _eval_broadcast_stereo_audio_master_chain(
    inp: dict[str, Any], exp: dict[str, Any]
) -> tuple[bool, str]:
    plugin_id = str(inp.get("plugin_id", "ffmpeg_two_pass_master"))
    measured = {str(k): float(v) for k, v in dict(inp.get("measured_loudnorm", {})).items()}

    with tempfile.TemporaryDirectory(prefix="persiancraft_eval_audio_") as tmp_dir:
        root = Path(tmp_dir)
        settings = Settings(
            env="test",
            base_dir=REPO_ROOT,
            config_dir=REPO_ROOT / "config",
            data_dir=root / "data",
            assets_dir=root / "assets",
            backups_dir=root / "backups",
            auth_disabled_in_tests=True,
        )
        registry = register_builtin_plugins(PluginRegistry(), settings)
        master = registry.get(plugin_id)
        if not isinstance(master, FfmpegTwoPassAudioMaster):
            return False, f"Plugin {plugin_id!r} is not FfmpegTwoPassAudioMaster: {type(master)}"

        expected_tp = float(exp.get("true_peak_dbtp", -1.5))
        actual_tp = float(master.manifest.config.get("true_peak_dbtp", 0.0))
        if actual_tp != expected_tp:
            return False, f"config/plugins.json true_peak_dbtp={actual_tp}, expected {expected_tp}"

        spec = ProjectSpecV1(
            project_meta=ProjectMeta(
                id="eval_case_20_audio",
                title="مسترینگ استریو پخش",
                lang="fa",
            ),
            beats=[
                BeatSpec(
                    id="b0",
                    index=0,
                    is_hook=True,
                    display_text="سلام دنیا",
                    tts_text="سلام دنیا",
                    target_duration_ms=2000,
                )
            ],
        )

        solo_args = master.build_master_ffmpeg_args(
            root / "voice.wav",
            root / "solo_out.m4a",
            spec,
            measured_loudnorm=measured,
        )
        bgm_args = master.build_master_ffmpeg_args(
            root / "voice.wav",
            root / "bgm_out.m4a",
            spec,
            bgm_path=root / "bgm.wav",
            measured_loudnorm=measured,
        )

        expected_ac = str(exp.get("channels", "2"))
        tp_token = str(exp.get("tp_token", "TP=-1.5"))
        ordered_tokens = [str(tok) for tok in exp.get("ordered_chain_tokens", [])]

        for label, args, filter_flag in (
            ("solo", solo_args, "-af"),
            ("bgm", bgm_args, "-filter_complex"),
        ):
            if _extract_flag_value(args, "-ac") != expected_ac:
                return False, f"{label} args missing -ac {expected_ac}: {args}"
            if _extract_flag_value(args, "-ar") != "48000":
                return False, f"{label} args missing -ar 48000: {args}"
            filter_graph = _extract_flag_value(args, filter_flag)
            if not filter_graph:
                return False, f"{label} args missing {filter_flag}"
            if tp_token not in filter_graph:
                return False, f"{label} filtergraph missing {tp_token!r}: {filter_graph}"

            cursor = -1
            for tok in ordered_tokens:
                pos = filter_graph.find(tok, cursor + 1)
                if pos < 0:
                    return (
                        False,
                        f"{label} filtergraph missing ordered token {tok!r} after pos {cursor}: "
                        f"{filter_graph}",
                    )
                cursor = pos

        bgm_graph = _extract_flag_value(bgm_args, "-filter_complex") or ""
        pre_sc_norm = str(exp.get("bgm_pre_sidechain_norm", ""))
        sc_tok = str(exp.get("sidechain_token", ""))
        norm_idx = bgm_graph.find(pre_sc_norm)
        sc_idx = bgm_graph.find(sc_tok)
        if norm_idx < 0 or sc_idx < 0 or norm_idx >= sc_idx:
            return (
                False,
                f"BGM stereo normalization must precede sidechaincompress: {bgm_graph}",
            )

        pass1_args = master.build_pass1_analysis_args(
            root / "voice.wav", spec, bgm_path=root / "bgm.wav"
        )
        pass1_graph = _extract_flag_value(pass1_args, "-filter_complex") or ""
        if tp_token not in pass1_graph or "print_format=json" not in pass1_graph:
            return False, f"Pass 1 analysis graph missing {tp_token!r} or print_format=json"
        if pass1_graph.find(pre_sc_norm) < 0 or pass1_graph.find(pre_sc_norm) >= pass1_graph.find(
            sc_tok
        ):
            return False, f"Pass 1 BGM stereo normalization must precede sidechain: {pass1_graph}"

    return True, ""


def _eval_gate4_tamper_and_unverified_export_block(
    inp: dict[str, Any], exp: dict[str, Any]
) -> tuple[bool, str]:
    artifact_name = str(inp.get("artifact_name", "gate4_eval_short.mp4"))
    artifact_payload = str(inp.get("artifact_payload", "persiancraft-gate4-eval-artifact-v6"))
    rejected_verdicts = [str(v) for v in inp.get("rejected_verdicts", ["UNVERIFIED", "FAIL"])]
    non_ascii_digit = str(inp.get("non_ascii_digit", "۰"))

    with tempfile.TemporaryDirectory(prefix="persiancraft_eval_gate4_") as tmp_dir:
        root = Path(tmp_dir)
        artifact = root / artifact_name
        artifact.write_bytes(artifact_payload.encode("utf-8"))
        art_sha = sha256_file(artifact)
        art_bytes = artifact.stat().st_size
        created_utc = datetime.now(UTC).isoformat()

        def _build_signed_receipt(
            verdict: str,
            *,
            artifact_sha: str = art_sha,
            receipt_sha_override: str | None = None,
        ) -> dict[str, Any]:
            rec: dict[str, Any] = {
                "schema": RECEIPT_SCHEMA,
                "created_utc": created_utc,
                "verdict": verdict,
                "artifact": {
                    "path": str(artifact.resolve()),
                    "bytes": art_bytes,
                    "sha256": artifact_sha,
                },
                "checks": [{"id": "duration_s", "ok": verdict == "PASS"}],
            }
            rec["receipt_sha256"] = (
                receipt_sha_override
                if receipt_sha_override is not None
                else _canonical_sha256(rec)
            )
            return rec

        # 1. Valid PASS receipt accepted
        valid_path = write_receipt(_build_signed_receipt("PASS"), root / "valid_pass.json")
        ok_valid, probs_valid = verify_receipt(
            valid_path, expected_artifact=artifact, allowed_artifact_roots=[root]
        )
        if ok_valid is not bool(exp.get("valid_pass_accepted", True)) or probs_valid:
            return False, f"Valid PASS receipt rejected: ok={ok_valid}, problems={probs_valid}"

        # 2. Signed UNVERIFIED and FAIL verdicts rejected
        for bad_verdict in rejected_verdicts:
            bad_path = write_receipt(
                _build_signed_receipt(bad_verdict), root / f"bad_{bad_verdict.lower()}.json"
            )
            ok_bad, probs_bad = verify_receipt(
                bad_path, expected_artifact=artifact, allowed_artifact_roots=[root]
            )
            if ok_bad is not (not bool(exp.get("rejected_verdicts_blocked", True))) or not any(
                "PASS" in p for p in probs_bad
            ):
                return (
                    False,
                    f"Verdict {bad_verdict!r} was not rejected with PASS problem: "
                    f"ok={ok_bad}, problems={probs_bad}",
                )

        # 3. Tampered receipt body after signing rejected
        tampered_rec = _build_signed_receipt("PASS")
        tampered_rec["checks"].append({"id": "forged_check", "ok": True})
        tampered_path = write_receipt(tampered_rec, root / "tampered_receipt.json")
        ok_tamper, probs_tamper = verify_receipt(
            tampered_path, expected_artifact=artifact, allowed_artifact_roots=[root]
        )
        if ok_tamper is not (not bool(exp.get("tampered_receipt_blocked", True))) or not any(
            "receipt_sha256" in p for p in probs_tamper
        ):
            return (
                False,
                f"Tampered receipt not rejected: ok={ok_tamper}, problems={probs_tamper}",
            )

        # 4. Tampered artifact SHA-256 (even with re-signed receipt_sha256) rejected
        flipped_first = "1" if art_sha[0] == "0" else "0"
        wrong_art_sha = flipped_first + art_sha[1:]
        wrong_art_path = write_receipt(
            _build_signed_receipt("PASS", artifact_sha=wrong_art_sha),
            root / "tampered_artifact_sha.json",
        )
        ok_art, probs_art = verify_receipt(
            wrong_art_path, expected_artifact=artifact, allowed_artifact_roots=[root]
        )
        if ok_art is not (not bool(exp.get("tampered_artifact_sha_blocked", True))) or not any(
            "sha256" in p for p in probs_art
        ):
            return (
                False,
                f"Tampered artifact sha256 not rejected: ok={ok_art}, problems={probs_art}",
            )

        # 5. Non-ASCII digests rejected for BOTH receipt_sha256 and artifact.sha256
        non_ascii_digest = non_ascii_digit * 64
        non_ascii_rec_path = write_receipt(
            _build_signed_receipt("PASS", receipt_sha_override=non_ascii_digest),
            root / "non_ascii_receipt_sha.json",
        )
        ok_na_rec, probs_na_rec = verify_receipt(
            non_ascii_rec_path, expected_artifact=artifact, allowed_artifact_roots=[root]
        )
        non_ascii_art_path = write_receipt(
            _build_signed_receipt("PASS", artifact_sha=non_ascii_digest),
            root / "non_ascii_artifact_sha.json",
        )
        ok_na_art, probs_na_art = verify_receipt(
            non_ascii_art_path, expected_artifact=artifact, allowed_artifact_roots=[root]
        )
        expect_blocked = bool(exp.get("non_ascii_digest_blocked", True))
        if (
            (ok_na_rec is expect_blocked)
            or (ok_na_art is expect_blocked)
            or (
                expect_blocked
                and (
                    not any("receipt_sha256" in p for p in probs_na_rec)
                    or not any("sha256" in p for p in probs_na_art)
                )
            )
        ):
            return (
                False,
                f"Non-ASCII digest not blocked cleanly: rec=({ok_na_rec}, {probs_na_rec}), "
                f"art=({ok_na_art}, {probs_na_art})",
            )

    return True, ""


def _eval_c2pa_v21_eu_art50_and_youtube_rmw(
    inp: dict[str, Any], exp: dict[str, Any]
) -> tuple[bool, str]:
    for bad_ver in inp.get("rejected_c2pa_versions", ["2.0", "1.4", "۲.۱"]):
        rejected = False
        try:
            DisclosureProfile(c2pa_spec_version=str(bad_ver))
        except ValidationError:
            rejected = True
        if not rejected:
            return False, f"Legacy/invalid c2pa_spec_version {bad_ver!r} was not rejected"

    watermark_rejected = False
    try:
        DisclosureProfile(
            eu_ai_act_art50_enabled=True,
            preserve_audio_provenance_watermark=False,
        )
    except ValidationError:
        watermark_rejected = True
    if not watermark_rejected:
        return False, "EU AI Act Art. 50 allowed preserve_audio_provenance_watermark=False"

    valid_version = str(inp.get("valid_c2pa_version", "2.1"))
    profile = DisclosureProfile(
        voice_provenance=VoiceProvenance.STOCK_AI,
        realistic_synthetic_visuals=True,
        studio_disclosure_confirmed=True,
        c2pa_explicit_opt_in=True,
        c2pa_spec_version=valid_version,
        eu_ai_act_art50_enabled=True,
    )
    if profile.c2pa_spec_version != valid_version or not profile.requires_youtube_synthetic_label():
        return False, f"Unexpected DisclosureProfile state: {profile.model_dump()}"

    assertion = profile.build_c2pa_actions_assertion()
    if assertion.get("spec_version") != valid_version:
        return False, f"Unexpected C2PA spec_version: {assertion}"
    if assertion.get("label") != str(exp.get("c2pa_label", "c2pa.actions.v2")):
        return False, f"Unexpected C2PA label: {assertion}"

    actions = (assertion.get("data") or {}).get("actions") or []
    if not actions or actions[0].get("action") != str(exp.get("c2pa_action", "c2pa.created")):
        return False, f"Missing c2pa.created action: {assertion}"
    if actions[0].get("digitalSourceType") != str(exp["iptc_uri"]):
        return False, f"Missing IPTC trainedAlgorithmicMedia URI: {assertion}"

    eu_art50 = assertion.get("eu_ai_act_art50") or {}
    if (
        eu_art50.get("enabled") is not True
        or eu_art50.get("enforceable_since") != str(exp.get("eu_art50_date", "2026-08-02"))
        or eu_art50.get("preserve_audio_provenance_watermark") is not True
    ):
        return False, f"Invalid EU AI Act Art. 50 block: {eu_art50}"

    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="eval_case_22_proj", title="آزمون C2PA و یوتیوب"),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="سلام",
                tts_text="سلام",
            )
        ],
        disclosure=profile,
    )
    graph = CompositionGraphBuilder().compile(spec)
    manifest = MultiPlatformExportProvider().build_export_manifest(spec, graph)
    yt = manifest.get("youtube_shorts") or {}
    if (yt.get("api_v3_status_patch") or {}).get("containsSyntheticMedia") is not True:
        return False, f"Export manifest missing containsSyntheticMedia=True: {yt}"
    if yt.get("api_v3_status_update_strategy") != "read_modify_write":
        return False, f"Unexpected api_v3_status_update_strategy: {yt}"
    preserved_declared = set(yt.get("api_v3_preserved_status_fields") or [])
    for field in exp.get("preserved_youtube_fields", []):
        key = str(field)
        if key not in preserved_declared:
            return False, f"Export manifest missing preserved status field {key!r}: {yt}"
    if yt.get("persist_disclosure_in_sqlite_required") is not True:
        return False, f"Export manifest missing persist_disclosure_in_sqlite_required=True: {yt}"
    if yt.get("youtube_synthetic_media_submitted") is not False:
        return False, f"Unexpected initial youtube_synthetic_media_submitted: {yt}"

    existing = dict(inp.get("existing_youtube_status", {}))
    snapshot = dict(existing)
    with tempfile.TemporaryDirectory() as tmpdir:
        db = Database(Path(tmpdir) / "eval_case_22.db")
        try:
            updated = db.mark_youtube_synthetic_media(
                spec.project_meta.id,
                existing_youtube_status=existing,
            )
            persisted = db.get_disclosure_record(spec.project_meta.id)
        finally:
            db.close_all()

    if existing != snapshot:
        return False, "mark_youtube_synthetic_media mutated input existing_status dict"
    if not persisted or persisted.get("youtube_contains_synthetic_media") != 1:
        return False, f"SQLite disclosure_records did not persist synthetic flag: {persisted}"

    merged = updated.get("youtube_status_update_payload") or {}
    for field in exp.get("preserved_youtube_fields", []):
        key = str(field)
        if merged.get(key) != snapshot.get(key):
            return (
                False,
                f"YouTube RMW clobbered {key!r}: got {merged.get(key)!r}, "
                f"want {snapshot.get(key)!r}",
            )
    if merged.get("containsSyntheticMedia") is not True:
        return False, f"YouTube RMW did not set containsSyntheticMedia=True: {merged}"

    submitted_spec = spec.model_copy(
        update={
            "disclosure": profile.model_copy(update={"youtube_synthetic_media_submitted": True})
        }
    )
    submitted_manifest = MultiPlatformExportProvider().build_export_manifest(
        submitted_spec, graph
    )
    if (
        (submitted_manifest.get("youtube_shorts") or {}).get("youtube_synthetic_media_submitted")
        is not True
    ):
        return (
            False,
            "Export manifest did not reflect persisted youtube_synthetic_media_submitted=True",
        )

    return True, ""


EvaluatorFn = Callable[[dict[str, Any], dict[str, Any]], tuple[bool, str]]

EVALUATORS: dict[str, EvaluatorFn] = {
    "colloquial_zwnj_preservation": _eval_colloquial_zwnj,
    "dual_track_currency_and_jalali_date": _eval_dual_track,
    "tone_register_consistency": _eval_tone_register,
    "homograph_and_kasra_preservation": _eval_homograph_and_kasra,
    "triple_safe_zone_containment": _eval_triple_safe,
    "caption_reading_speed_r17": _eval_r17_reading_speed,
    "uts55_line_break_spoofing_block": _eval_uts55_line_break,
    "ram_tiered_matting_safety": _eval_ram_tiered_matting,
    "tiered_offline_aligners": _eval_tiered_offline_aligners,
    "elevenlabs_legacy_voice_sunset": _eval_elevenlabs_legacy_voice,
    "crosswalk_1_to_n_no_dup": _eval_crosswalk_1_to_n_no_dup,
    "scribe_wer_cer_persian_norm": _eval_scribe_wer_cer_persian_norm,
    "atempo_timeline_sync": _eval_atempo_timeline_sync,
    "shekar_diacritic_protection": _eval_shekar_diacritic_protection,
    "api_put_project_uts55_spoofing": _eval_api_put_project_uts55_spoofing,
    "concurrent_credit_ledger_reserve": _eval_concurrent_credit_ledger_reserve,
    "cancelled_error_credit_release": _eval_cancelled_error_credit_release,
    "offline_aligner_real_wav_file": _eval_offline_aligner_real_wav_file,
    "bold_outline_rtl_ass_no_backplate": _eval_bold_outline_rtl_ass_no_backplate,
    "broadcast_stereo_audio_master_chain": _eval_broadcast_stereo_audio_master_chain,
    "gate4_tamper_and_unverified_export_block": _eval_gate4_tamper_and_unverified_export_block,
    "c2pa_v21_eu_art50_and_youtube_rmw": _eval_c2pa_v21_eu_art50_and_youtube_rmw,
}


def run_eval_suite(
    cases_path: Path | None = None,
    *,
    trials: int = 3,
) -> dict[str, Any]:
    """Run all golden eval cases `trials` times and report pass@k and pass^k (`pass^3`)."""
    if trials < 1:
        raise ValueError("trials must be >= 1")

    resolved_path = Path(cases_path) if cases_path is not None else DEFAULT_CASES_PATH
    raw = json.loads(resolved_path.read_text(encoding="utf-8"))
    cases = raw.get("cases", [])
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"No eval cases found in {resolved_path}")

    results: list[dict[str, Any]] = []
    for case in cases:
        case_id = str(case["id"])
        case_name = str(case["name"])
        evaluator_name = str(case["evaluator"])
        case_input = dict(case.get("input", {}))
        case_expected = dict(case.get("expected", {}))

        evaluator = EVALUATORS.get(evaluator_name)
        passed_trials = 0
        errors: list[str] = []

        for trial_idx in range(1, trials + 1):
            if evaluator is None:
                errors.append(f"trial {trial_idx}: unknown evaluator {evaluator_name!r}")
                continue
            try:
                ok, reason = evaluator(case_input, case_expected)
            except Exception as exc:
                ok = False
                reason = f"{type(exc).__name__}: {exc}"
            if ok:
                passed_trials += 1
            else:
                errors.append(f"trial {trial_idx}: {reason}")

        results.append(
            {
                "id": case_id,
                "name": case_name,
                "evaluator": evaluator_name,
                "trials": trials,
                "passed_trials": passed_trials,
                "pass_at_k": passed_trials >= 1,
                "pass_pow_k": passed_trials == trials,
                "errors": errors,
            }
        )

    total_cases = len(results)
    pass_at_k = round(sum(1 for r in results if r["pass_at_k"]) / total_cases, 4)
    pass_pow_k = round(sum(1 for r in results if r["pass_pow_k"]) / total_cases, 4)
    all_passed = total_cases > 0 and all(bool(r["pass_pow_k"]) for r in results)

    return {
        "schema_version": "1.0",
        "trials": trials,
        "total_cases": total_cases,
        "pass_at_k": pass_at_k,
        "pass_pow_k": pass_pow_k,
        "all_passed": all_passed,
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run PersianCraft Studio deterministic evals.")
    parser.add_argument(
        "--cases",
        type=Path,
        default=None,
        help="Optional path to golden cases JSON.",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=3,
        help="Number of trials per case for pass^k stability (default: 3).",
    )
    args = parser.parse_args(argv)
    report = run_eval_suite(cases_path=args.cases, trials=args.trials)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["pass_pow_k"] == 1.0 and report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
