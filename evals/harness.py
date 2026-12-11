"""Deterministic ecc:eval-harness runner computing pass@k and pass^k (`pass^3 = 1.00`)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from persiancraft.compositor.graph import DEFAULT_SAFE_ZONES, check_safe_zone
from persiancraft.compositor.linter import ProjectLinter
from persiancraft.core.domain import (
    BeatSpec,
    ProjectMeta,
    ProjectSpecV1,
    RectPx,
    SafeZonePolicy,
    WordTimelineV1,
    WordTiming,
)
from persiancraft.core.persian import ZWNJ
from persiancraft.core.persian_tones import check_tone_register_consistency
from persiancraft.core.security import (
    SecurityViolationError,
    has_spoofed_line_breaks,
    reject_line_break_spoofing,
)
from persiancraft.pipeline.runner import _rescale_word_timeline_for_atempo
from persiancraft.providers.aligner.adapters import (
    ElevenLabsNativeAligner,
    FasterWhisperStableTsAligner,
    MmsOnnxQ8Aligner,
)
from persiancraft.providers.media.matting import CommercialMattingProvider
from persiancraft.providers.persian_nlp.adapters import (
    PersianG2pTinyAdapter,
    PersianTextPipeline,
    ShekarNormalizerAdapter,
)
from persiancraft.providers.voice.elevenlabs_qa_scribe import compute_persian_wer
from persiancraft.providers.voice.elevenlabs_rest import (
    LEGACY_VOICE_SUNSET_ISO,
    is_legacy_voice_id,
    validate_voice_id,
)

DEFAULT_CASES_PATH: Path = Path(__file__).resolve().parent / "persian_golden_cases.json"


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
        if not has_spoofed_line_breaks(sample_str):
            return False, f"has_spoofed_line_breaks missed {sample_str!r}"
        blocked = False
        try:
            reject_line_break_spoofing(sample_str)
        except SecurityViolationError:
            blocked = True
        if blocked is not bool(exp.get("spoofed_blocked", True)):
            return False, f"UTS #55 block failed for {sample_str!r}"

    clean = str(inp["clean_zwnj_sample"])
    if has_spoofed_line_breaks(clean):
        return False, "Clean ZWNJ sample falsely flagged as spoofed"
    passed = reject_line_break_spoofing(clean)
    if passed != clean:
        return False, "Clean ZWNJ sample was mutated"
    if bool(exp.get("preserve_zwnj", True)) and ZWNJ not in passed:
        return False, "ZWNJ was stripped from clean sample"

    return True, ""


def _eval_commercial_matting(inp: dict[str, Any], exp: dict[str, Any]) -> tuple[bool, str]:
    provider = CommercialMattingProvider()
    selected = provider.select_model(runtime_profile=str(inp.get("profile_4gb", "4gb_safe")))
    if selected["model_id"] != str(exp["default_4gb_model"]):
        return False, f"Expected {exp['default_4gb_model']}, got {selected['model_id']}"
    if selected["license"] != str(exp["default_4gb_license"]):
        return False, f"Unexpected license {selected['license']}"
    if bool(selected["onnx_cpu_mem_arena"]) is not bool(exp["onnx_cpu_mem_arena"]):
        return False, "onnx_cpu_mem_arena must be False"

    blocked_model = str(inp["blocked_model"])
    for profile in ("4gb_safe", "6gb_studio"):
        rejected = False
        try:
            provider.select_model(runtime_profile=profile, requested_model=blocked_model)
        except ValueError:
            rejected = True
        if rejected is not bool(exp.get("blocked_model_rejected", True)):
            return False, f"Blocked model {blocked_model!r} was not rejected on {profile}"

    return True, ""


def _eval_non_commercial_aligner(inp: dict[str, Any], exp: dict[str, Any]) -> tuple[bool, str]:
    mms = MmsOnnxQ8Aligner()
    whisper = FasterWhisperStableTsAligner()
    sample_text = str(inp.get("sample_text", "سلام دنیا"))

    if mms.manifest.enabled is not bool(exp["mms_enabled"]):
        return False, f"Expected mms enabled={exp['mms_enabled']}, got {mms.manifest.enabled}"
    if bool(mms.healthcheck()["commercial_safe"]) is not bool(exp["mms_commercial_safe"]):
        return False, "Expected mms commercial_safe=False"

    raised_perm = False
    try:
        mms.align(Path("sample.wav"), sample_text)
    except PermissionError:
        raised_perm = True
    if raised_perm is not bool(exp["mms_raises_permission_error"]):
        return False, "MmsOnnxQ8Aligner.align did not raise PermissionError by default"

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


EvaluatorFn = Callable[[dict[str, Any], dict[str, Any]], tuple[bool, str]]

EVALUATORS: dict[str, EvaluatorFn] = {
    "colloquial_zwnj_preservation": _eval_colloquial_zwnj,
    "dual_track_currency_and_jalali_date": _eval_dual_track,
    "tone_register_consistency": _eval_tone_register,
    "homograph_and_kasra_preservation": _eval_homograph_and_kasra,
    "triple_safe_zone_containment": _eval_triple_safe,
    "caption_reading_speed_r17": _eval_r17_reading_speed,
    "uts55_line_break_spoofing_block": _eval_uts55_line_break,
    "commercial_matting_enforcement": _eval_commercial_matting,
    "non_commercial_aligner_block": _eval_non_commercial_aligner,
    "elevenlabs_legacy_voice_sunset": _eval_elevenlabs_legacy_voice,
    "crosswalk_1_to_n_no_dup": _eval_crosswalk_1_to_n_no_dup,
    "scribe_wer_cer_persian_norm": _eval_scribe_wer_cer_persian_norm,
    "atempo_timeline_sync": _eval_atempo_timeline_sync,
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
