"""Track D Domain 10 contract tests: CI/CD hardening, uv.lock sync & Golden Evals 19-22."""

from __future__ import annotations

import json
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

from evals.harness import DEFAULT_CASES_PATH, EVALUATORS, run_eval_suite

REPO_ROOT = Path(__file__).resolve().parents[1]
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
RENDER_STUDIO_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "render-studio.yml"
NIGHTLY_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "nightly-deep-qa.yml"
UV_LOCK_PATH = REPO_ROOT / "uv.lock"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"


def _load_yaml(path: Path) -> dict[str, Any]:
    parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(parsed, dict), f"Expected YAML mapping in {path}"
    return parsed


def test_ci_workflow_locked_sync_dual_coverage_and_full_esm_sweep() -> None:
    raw = CI_WORKFLOW.read_text(encoding="utf-8")
    assert "--frozen" not in raw, "ci.yml must migrate all --frozen flags to --locked"

    workflow = _load_yaml(CI_WORKFLOW)
    py_steps = workflow["jobs"]["python-quality"]["steps"]
    step_runs = [str(step.get("run") or "") for step in py_steps]

    lock_check_indices = [idx for idx, run in enumerate(step_runs) if "uv lock --check" in run]
    locked_sync_indices = [
        idx
        for idx, run in enumerate(step_runs)
        if "uv sync --locked --python 3.12 --extra dev" in run
    ]
    assert lock_check_indices, "ci.yml python-quality missing 'uv lock --check' step"
    assert locked_sync_indices, "ci.yml python-quality missing 'uv sync --locked' step"
    assert lock_check_indices[0] < locked_sync_indices[0], (
        "'uv lock --check' must run before 'uv sync --locked'"
    )

    scoped_cov_steps = [
        run
        for run in step_runs
        if "--cov-branch" in run
        and "--cov-fail-under=85" in run
        and "--cov=persiancraft.providers.video_gen" in run
        and "--cov=persiancraft.api.routers.video_providers" in run
        and "--cov=persiancraft.providers.render.plate_mux" in run
    ]
    assert len(scoped_cov_steps) == 1, "ci.yml missing scoped >=85% branch coverage gate"
    ffmpeg_install_indices = [idx for idx, run in enumerate(step_runs) if "ffmpeg" in run]
    scoped_cov_indices = [
        idx for idx, run in enumerate(step_runs) if "--cov-fail-under=85" in run
    ]
    assert ffmpeg_install_indices and ffmpeg_install_indices[0] < scoped_cov_indices[0], (
        "ci.yml must ensure ffmpeg is installed before the scoped >=85% coverage gate"
    )
    scoped_run = scoped_cov_steps[0]
    for expected_test_target in (
        "tests/video_gen",
        "tests/test_track_b_render_cdp_ffmpeg.py",
        "tests/test_track_b_render_ass_cdp.py",
        "tests/test_cutaway_plate_and_ass.py",
    ):
        assert expected_test_target in scoped_run

    global_cov_steps = [
        run
        for run in step_runs
        if "--cov=persiancraft " in run
        and "--cov-branch" in run
        and "--cov-fail-under=80" in run
    ]
    assert len(global_cov_steps) == 1, "ci.yml missing global >=80% branch coverage gate"
    assert '-m "not slow"' in global_cov_steps[0], (
        "ci.yml global coverage gate must filter out @pytest.mark.slow tests"
    )
    all_py_runs = "\n".join(step_runs)
    assert "cmp -s TIERS.md persiancraft/agent_docs/tiers.md" in all_py_runs
    assert "uvx vulture==2.16 persiancraft scripts tests --min-confidence 100" in all_py_runs
    assert "-X importtime" in all_py_runs
    assert "persiancraft.pipeline.runner" in all_py_runs

    pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    pytest_opts = pyproject["tool"]["pytest"]["ini_options"]
    assert pytest_opts.get("strict_markers") is True
    assert pytest_opts.get("asyncio_default_fixture_loop_scope") == "function"
    assert any(str(m).startswith("slow:") for m in pytest_opts.get("markers", []))

    renderer_steps = workflow["jobs"]["renderer-check"]["steps"]
    esm_runs = [
        str(step.get("run") or "")
        for step in renderer_steps
        if "node --check" in str(step.get("run") or "")
    ]
    assert len(esm_runs) == 1
    esm_script = esm_runs[0]
    assert "find renderer " in esm_script
    assert "-path '*/node_modules'" in esm_script
    assert "-name '*.mjs' -o -name '*.js'" in esm_script
    assert "xargs -0 -n1 node --check" in esm_script
    assert "find renderer/engine " in esm_script
    assert "find renderer/scenes " in esm_script
    assert "find renderer/templates " in esm_script
    assert "renderer/engine/*.mjs" not in esm_script

    esm_files = sorted(
        [
            *(REPO_ROOT / "renderer").rglob("*.mjs"),
            *(REPO_ROOT / "renderer").rglob("*.js"),
        ]
    )
    assert len(esm_files) >= 16, f"Expected full renderer ESM suite, found {len(esm_files)}"
    node_bin = shutil.which("node")
    if node_bin is not None:
        for esm_file in esm_files:
            proc = subprocess.run(  # noqa: S603
                [node_bin, "--check", str(esm_file)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
                shell=False,
                timeout=15,
            )
            assert proc.returncode == 0, f"node --check failed on {esm_file}:\n{proc.stderr}"


def test_nightly_deep_qa_workflow_uses_locked_sync_and_sbom_export() -> None:
    raw = NIGHTLY_WORKFLOW.read_text(encoding="utf-8")
    assert "--frozen" not in raw, "nightly-deep-qa.yml must migrate all --frozen flags to --locked"

    workflow = _load_yaml(NIGHTLY_WORKFLOW)
    fuzz_steps = workflow["jobs"]["deep-fuzzing"]["steps"]
    fuzz_runs = "\n".join(str(step.get("run") or "") for step in fuzz_steps)
    assert "uv sync --locked --python 3.12 --extra dev" in fuzz_runs
    assert "tests/contract/test_openapi_fuzz.py" in fuzz_runs

    slow_steps = workflow["jobs"]["slow-pytest"]["steps"]
    slow_runs = "\n".join(str(step.get("run") or "") for step in slow_steps)
    assert "uv sync --locked --python 3.12 --extra dev" in slow_runs
    assert ".venv/bin/pytest -m slow" in slow_runs

    sbom_steps = workflow["jobs"]["cyclonedx-sbom"]["steps"]
    sbom_runs = "\n".join(str(step.get("run") or "") for step in sbom_steps)
    assert "uv export" in sbom_runs
    assert "--locked" in sbom_runs
    assert "--all-extras" in sbom_runs
    assert "--format cyclonedx1.5" in sbom_runs
    assert "--preview-features sbom-export" in sbom_runs

    osv_steps = workflow["jobs"]["osv-dependency-audit"]["steps"]
    osv_runs = "\n".join(str(step.get("run") or "") for step in osv_steps)
    assert "go install" not in raw, "nightly-deep-qa.yml must not use uncached go install"
    assert (
        "https://github.com/google/osv-scanner/releases/download/v2.7.1/osv-scanner_linux_amd64"
        in osv_runs
    )
    assert "fb7dab19a8bd9bbe5c3189f09d4b7ee1820c9553a23bac202648a56efd2f6ee8" in osv_runs
    assert "7e07392792f013c036543008bb744272e384a88421a43a2b3dafa6da954589a6" in osv_runs
    assert "sha256sum -c -" in osv_runs
    assert "gh attestation verify" in osv_runs
    assert "--repo google/osv-scanner" in osv_runs
    assert "--predicate-type https://slsa.dev/provenance/v0.2" in osv_runs
    assert (
        "--signer-workflow "
        "slsa-framework/slsa-github-generator/.github/workflows/generator_generic_slsa3.yml"
        in osv_runs
    )
    assert "--source-ref refs/tags/v2.7.1" in osv_runs
    assert "--deny-self-hosted-runners" in osv_runs
    assert "scan --lockfile=uv.lock" in osv_runs


def test_render_studio_workflow_uses_locked_no_dev_sync() -> None:
    raw = RENDER_STUDIO_WORKFLOW.read_text(encoding="utf-8")
    assert "uv venv --python 3.12 .venv" not in raw
    assert "uv pip install --python .venv/bin/python -e ." not in raw

    workflow = _load_yaml(RENDER_STUDIO_WORKFLOW)
    steps = workflow["jobs"]["run-studio-pipeline"]["steps"]
    step_runs = "\n".join(str(step.get("run") or "") for step in steps)
    assert "uv sync --locked --python 3.12 --no-dev" in step_runs


def test_uv_lock_matches_pyproject_version_and_extras() -> None:
    pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    lock_data = tomllib.loads(UV_LOCK_PATH.read_text(encoding="utf-8"))

    project_version = pyproject["project"]["version"]
    assert pyproject.get("tool", {}).get("uv", {}).get("exclude-newer") == "7 days"
    pkg_overrides = pyproject.get("tool", {}).get("uv", {}).get("exclude-newer-package", {})
    assert pkg_overrides == {
        "fastmcp": "2026-12-12T01:00:00Z",
        "fastmcp-slim": "2026-12-12T01:00:00Z",
    }
    assert lock_data.get("options", {}).get("exclude-newer-span") == "P7D"

    pyproject_cutaway = pyproject["project"]["optional-dependencies"]["cutaway"]
    assert any(spec.startswith("skia-python") for spec in pyproject_cutaway)
    assert not any(
        spec.startswith(("skia-harfbuzz", "pictex")) for spec in pyproject_cutaway
    )

    pkg_entries = [
        pkg
        for pkg in lock_data.get("package", [])
        if pkg.get("name") == "persiancraft-studio"
    ]
    assert len(pkg_entries) == 1
    assert pkg_entries[0]["version"] == project_version

    opt_deps = pkg_entries[0].get("optional-dependencies", {})
    assert "cutaway" in opt_deps
    assert "nlp-onnx" in opt_deps
    cutaway_names = {dep["name"] for dep in opt_deps["cutaway"]}
    assert "skia-python" in cutaway_names
    assert "skia-harfbuzz" not in cutaway_names
    assert "pictex" not in cutaway_names
    all_locked_names = {pkg.get("name") for pkg in lock_data.get("package", [])}
    assert "skia-harfbuzz" not in all_locked_names
    assert "pictex" not in all_locked_names
    assert {"onnxruntime", "numpy"} <= {dep["name"] for dep in opt_deps["nlp-onnx"]}

    uv_bin = shutil.which("uv")
    if uv_bin is not None:
        proc = subprocess.run(  # noqa: S603
            [uv_bin, "lock", "--check"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
            shell=False,
            timeout=30,
        )
        assert proc.returncode == 0, f"uv lock --check failed:\n{proc.stdout}\n{proc.stderr}"


def test_golden_eval_cases_19_through_22_direct_evaluators_and_falsification() -> None:
    raw = json.loads(DEFAULT_CASES_PATH.read_text(encoding="utf-8"))
    cases_by_id = {str(case["id"]): case for case in raw["cases"]}

    expected_new_ids = (
        "case_19_bold_outline_rtl_ass_no_backplate",
        "case_20_broadcast_stereo_audio_master_chain",
        "case_21_gate4_tamper_and_unverified_export_block",
        "case_22_c2pa_v21_eu_art50_and_youtube_rmw",
    )
    for case_id in expected_new_ids:
        assert case_id in cases_by_id, f"Missing golden eval case {case_id}"
        case = cases_by_id[case_id]
        evaluator_name = str(case["evaluator"])
        assert evaluator_name in EVALUATORS, f"Missing evaluator {evaluator_name}"

        ok, reason = EVALUATORS[evaluator_name](dict(case["input"]), dict(case["expected"]))
        assert ok is True, f"{case_id} evaluator failed unexpectedly: {reason}"
        assert reason == ""

    # Negative falsification: each v6 evaluator must catch mutated expectations
    case_19 = cases_by_id["case_19_bold_outline_rtl_ass_no_backplate"]
    ok_19_bad, _ = EVALUATORS[case_19["evaluator"]](
        dict(case_19["input"]),
        {**dict(case_19["expected"]), "caption_style": "pill_box"},
    )
    assert ok_19_bad is False

    case_20 = cases_by_id["case_20_broadcast_stereo_audio_master_chain"]
    ok_20_bad, _ = EVALUATORS[case_20["evaluator"]](
        dict(case_20["input"]),
        {**dict(case_20["expected"]), "tp_token": "TP=-1.0"},
    )
    assert ok_20_bad is False

    case_21 = cases_by_id["case_21_gate4_tamper_and_unverified_export_block"]
    ok_21_bad, _ = EVALUATORS[case_21["evaluator"]](
        dict(case_21["input"]),
        {**dict(case_21["expected"]), "rejected_verdicts_blocked": False},
    )
    assert ok_21_bad is False

    case_22 = cases_by_id["case_22_c2pa_v21_eu_art50_and_youtube_rmw"]
    ok_22_bad, _ = EVALUATORS[case_22["evaluator"]](
        dict(case_22["input"]),
        {**dict(case_22["expected"]), "eu_art50_date": "2025-01-01"},
    )
    assert ok_22_bad is False

    for existing_flag in (True, False):
        existing_status = {
            **dict(case_22["input"]["existing_youtube_status"]),
            "containsSyntheticMedia": existing_flag,
        }
        existing_snapshot = dict(existing_status)
        ok_22_existing, msg_22_existing = EVALUATORS[case_22["evaluator"]](
            {**dict(case_22["input"]), "existing_youtube_status": existing_status},
            dict(case_22["expected"]),
        )
        assert ok_22_existing is True, msg_22_existing
        assert existing_status == existing_snapshot


@pytest.mark.parametrize("trials", [1])
def test_golden_eval_suite_runs_22_cases_pass(trials: int) -> None:
    report = run_eval_suite(trials=trials)
    assert report["total_cases"] == 22
    assert report["pass_at_k"] == 1.0
    assert report["pass_pow_k"] == 1.0
    assert report["all_passed"] is True
