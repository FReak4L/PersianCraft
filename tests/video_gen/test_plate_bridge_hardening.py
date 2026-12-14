"""plate_bridge & plate_mux hardening: CAS isolation, QA gates, disclosure, and stdlib probe."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from persiancraft.core.container import build_container
from persiancraft.pipeline.media_qa import run_silent_plate_qa
from persiancraft.providers.render.plate_mux import normalize_video_plate
from persiancraft.providers.video_gen.cas import compute_legacy_video_cas_key_v1
from persiancraft.providers.video_gen.config import load_video_providers_catalog
from persiancraft.providers.video_gen.models import VideoGenRequest
from persiancraft.providers.video_gen.plate_bridge import (
    PlateBridgeOptions,
    _build_shot_request,
    materialize_shot_manifest_plates,
)
from persiancraft.providers.video_gen.providers.fal import FalVideoProvider
from persiancraft.providers.video_gen.providers.runpod_comfy import (
    compute_legacy_comfyui_workflow_hash_v1,
    validate_comfyui_workflow_single_batch,
)

from ._helpers import FFMPEG, FFPROBE, REPO_ROOT, gen_moving_mp4, isolated_settings, valid_mp4_bytes


@pytest.mark.asyncio
async def test_goal3_coderabbit_hardening_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify conditioning CAS isolation, pre-dispatch zero-credit reject, missing-URL fail-closed,
    local_render_required, QA PASS-only, short-plate reject, and stdlib Blender importability."""
    monkeypatch.setenv("HIGGSFIELD_API_KEY", "test-hf-cr3-" + "00000000")
    monkeypatch.setenv("WAVESPEED_API_KEY", "test-ws-cr3-" + "00000000")
    cfg = isolated_settings(tmp_path / "cr3")
    container = build_container(cfg)
    try:
        # 1. Pre-dispatch rejection (wavespeed i2v missing first_frame) MUST NOT reserve credits
        with pytest.raises(ValueError, match="first_frame|reference_image"):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "predisp",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s_bad_i2v",
                            "duration_s": 5.0,
                            "mode": "i2v",
                            "provider_id": "wavespeed",
                            "prompt": "missing i2v image",
                        }
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-predisp",
                    output_dir=tmp_path / "out_predisp",
                    run_qa=False,
                ),
            )
        with container.db.read_connection() as conn:
            assert (
                conn.execute(
                    "SELECT COUNT(*) FROM credit_ledger WHERE project_id = ?",
                    ("proj-predisp",),
                ).fetchone()[0]
                == 0
            )

        # 2. Provider succeeded with NO download_url -> MUST mark UNKNOWN_OUTCOME (not RELEASED)
        c_nourl = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(
                    201,
                    json={
                        "request_id": "hf-nourl",
                        "status_url": "https://api.higgsfield.ai/requests/hf-nourl/status",
                    },
                )
                if r.method == "POST"
                else httpx.Response(200, json={"status": "completed"})
            )
        )
        hf = container.registry.get("higgsfield")
        hf.set_http_client(c_nourl, allow_in_test=True)  # type: ignore[attr-defined]
        with pytest.raises(RuntimeError, match="succeeded without download_url"):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "nourl_sub",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s_nourl",
                            "duration_s": 2.0,
                            "provider_id": "higgsfield",
                            "prompt": "missing url",
                        }
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-nourl",
                    output_dir=tmp_path / "out_nourl",
                    run_qa=False,
                    poll_base_s=0.005,
                ),
            )
        with container.db.read_connection() as conn:
            st = conn.execute(
                "SELECT status FROM credit_ledger WHERE project_id = ?",
                ("proj-nourl",),
            ).fetchone()["status"]
        assert st == "UNKNOWN_OUTCOME"
        await c_nourl.aclose()

        # 3. blender_local without source_video returns local_render_required & ignores stale files
        stale_dir = tmp_path / "stale_out"
        stale_dir.mkdir(parents=True, exist_ok=True)
        (stale_dir / "s_loc.mp4").write_bytes(b"stale")
        (stale_dir / "s_loc.qa.json").write_text("{}", encoding="utf-8")
        loc_res = await materialize_shot_manifest_plates(
            {
                "subject_id": "loc_sub",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [
                    {
                        "id": "s_loc",
                        "duration_s": 2.0,
                        "provider_id": "blender_local",
                        "prompt": "unrendered local",
                    }
                ],
            },
            container,
            PlateBridgeOptions(project_id="proj-loc", output_dir=stale_dir, run_qa=False),
        )
        loc_shot = loc_res["shots"][0]
        assert loc_shot["status"] == "local_render_required"
        assert loc_shot["plate_mp4"] is None
        assert loc_shot["qa_receipt"] is None

        # 4. Two otherwise identical I2V shots with DIFFERENT first frames NEVER share a CAS key
        if FFMPEG and FFPROBE:
            moving_src = gen_moving_mp4(tmp_path / "cond_src.mp4", duration_s=2.0)
            moving_bytes = moving_src.read_bytes()
            f1 = tmp_path / "frame1.png"
            f2 = tmp_path / "frame2.png"
            f1.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x01" * 32)
            f2.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x02" * 32)
            submit_calls = [0]

            def _cond_handler(request: httpx.Request) -> httpx.Response:
                if request.url.path == "/higgsfield-dop-standard" and request.method == "POST":
                    submit_calls[0] += 1
                    return httpx.Response(
                        201,
                        json={
                            "request_id": f"hf-cond-{submit_calls[0]}",
                            "status_url": (
                                f"https://api.higgsfield.ai/requests/hf-cond-{submit_calls[0]}/status"
                            ),
                        },
                    )
                return httpx.Response(
                    200,
                    json={
                        "status": "completed",
                        "video_url": "https://cdn.higgsfield.ai/out.mp4",
                    },
                )

            c_cond = httpx.AsyncClient(transport=httpx.MockTransport(_cond_handler))
            hf.set_http_client(c_cond, allow_in_test=True)  # type: ignore[attr-defined]
            res_cond = await materialize_shot_manifest_plates(
                {
                    "subject_id": "cond_sub",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s_f1",
                            "duration_s": 2.0,
                            "mode": "i2v",
                            "provider_id": "higgsfield",
                            "prompt": "same prompt",
                            "conditioning": [
                                {"role": "first_frame", "ref": str(f1), "mime_type": "image/png"}
                            ],
                        },
                        {
                            "id": "s_f2",
                            "duration_s": 2.0,
                            "mode": "i2v",
                            "provider_id": "higgsfield",
                            "prompt": "same prompt",
                            "conditioning": [
                                {"role": "first_frame", "ref": str(f2), "mime_type": "image/png"}
                            ],
                        },
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-cond",
                    output_dir=tmp_path / "out_cond",
                    run_qa=False,
                    poll_base_s=0.005,
                ),
                resolver=lambda _h: ["93.184.216.34"],
                cdn_transport=httpx.MockTransport(
                    lambda _r: httpx.Response(200, content=moving_bytes)
                ),
            )
            assert submit_calls[0] == 2
            assert res_cond["shots"][0]["cas_key"] != res_cond["shots"][1]["cas_key"]
            await c_cond.aclose()

            # 5. Short source (1s = 30 frames) rejected when 2s (60 frames) requested
            short_src = gen_moving_mp4(tmp_path / "short_1s.mp4", duration_s=1.0)
            with pytest.raises(ValueError, match="shorter than requested"):
                normalize_video_plate(
                    short_src,
                    tmp_path / "short_out.mp4",
                    fps=30,
                    width=360,
                    height=640,
                    n_frames=60,
                    profile="4gb_safe",
                )
            assert not (tmp_path / "short_out.mp4").exists()

            # 6. run_qa=True MUST reject UNVERIFIED AND preserve previously passing plate on disk
            unver_dir = tmp_path / "out_unver"
            unver_dir.mkdir(parents=True, exist_ok=True)
            prev_plate = unver_dir / "s_unver.mp4"
            prev_plate.write_bytes(b"previously-passing-plate-bytes")
            real_which = shutil.which
            monkeypatch.setattr(
                shutil,
                "which",
                lambda name, *a, **kw: None if name == "ffprobe" else real_which(name, *a, **kw),
            )
            try:
                with pytest.raises(RuntimeError, match="verdict=UNVERIFIED"):
                    await materialize_shot_manifest_plates(
                        {
                            "subject_id": "unver_sub",
                            "fps": 30,
                            "resolution": [360, 640],
                            "shots": [
                                {
                                    "id": "s_unver",
                                    "duration_s": 2.0,
                                    "provider_id": "blender_local",
                                    "source_video": str(moving_src),
                                    "prompt": "unverified qa",
                                }
                            ],
                        },
                        container,
                        PlateBridgeOptions(
                            project_id="proj-unver",
                            output_dir=unver_dir,
                            run_qa=True,
                        ),
                    )
                assert prev_plate.read_bytes() == b"previously-passing-plate-bytes"
            finally:
                monkeypatch.setattr(shutil, "which", real_which)

            # 6d. Paid clip preserves existing C2PA/EU disclosure flags & recovers after CAS error
            container.db.upsert_disclosure_record(
                "proj-recov",
                youtube_contains_synthetic_media=False,
                c2pa_applied=True,
                eu_ai_act_art50=True,
            )
            recov_submits = [0]

            def _recov_handler(request: httpx.Request) -> httpx.Response:
                if request.url.path == "/higgsfield-dop-standard" and request.method == "POST":
                    recov_submits[0] += 1
                    return httpx.Response(
                        201,
                        json={
                            "request_id": "hf-recov-1",
                            "status_url": "https://api.higgsfield.ai/requests/hf-recov-1/status",
                        },
                    )
                return httpx.Response(
                    200,
                    json={
                        "status": "completed",
                        "video_url": "https://cdn.higgsfield.ai/recov.mp4",
                    },
                )

            c_recov = httpx.AsyncClient(transport=httpx.MockTransport(_recov_handler))
            hf.set_http_client(c_recov, allow_in_test=True)  # type: ignore[attr-defined]
            real_put = container.video_cas.put_file
            fail_once = [True]

            def _flaky_put(*args: Any, **kwargs: Any) -> Path:
                if fail_once[0]:
                    fail_once[0] = False
                    raise OSError("simulated CAS storage outage")
                return real_put(*args, **kwargs)

            monkeypatch.setattr(container.video_cas, "put_file", _flaky_put)
            recov_manifest = {
                "subject_id": "recov_sub",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [
                    {
                        "id": "s_recov",
                        "duration_s": 2.0,
                        "provider_id": "higgsfield",
                        "prompt": "recoverable cas outage test",
                    }
                ],
            }
            recov_opts = PlateBridgeOptions(
                project_id="proj-recov",
                output_dir=tmp_path / "out_recov",
                run_qa=False,
                poll_base_s=0.005,
            )
            with pytest.raises(OSError, match="simulated CAS storage outage"):
                await materialize_shot_manifest_plates(
                    recov_manifest,
                    container,
                    recov_opts,
                    resolver=lambda _h: ["93.184.216.34"],
                    cdn_transport=httpx.MockTransport(
                        lambda _r: httpx.Response(200, content=moving_bytes)
                    ),
                )
            # Second run recovers durable staged download at 0 extra provider submits!
            res_recov = await materialize_shot_manifest_plates(
                recov_manifest,
                container,
                recov_opts,
                resolver=lambda _h: ["93.184.216.34"],
                cdn_transport=httpx.MockTransport(
                    lambda _r: httpx.Response(200, content=moving_bytes)
                ),
            )
            assert recov_submits[0] == 1
            assert res_recov["shots"][0]["cas_hit"] is True
            disc_recov = container.db.get_disclosure_record("proj-recov")
            assert disc_recov is not None
            assert disc_recov["youtube_contains_synthetic_media"] == 1
            assert disc_recov["c2pa_applied"] == 1
            assert disc_recov["eu_ai_act_art50"] == 1
            await c_recov.aclose()

            # 6b. Stale qa_receipt on disk is NOT returned when a subsequent run uses run_qa=False
            stale_qa_dir = tmp_path / "out_stale_qa"
            stale_qa_dir.mkdir(parents=True, exist_ok=True)
            (stale_qa_dir / "s_noqa.qa.json").write_text('{"verdict":"PASS"}', encoding="utf-8")
            noqa_res = await materialize_shot_manifest_plates(
                {
                    "subject_id": "noqa_sub",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s_noqa",
                            "duration_s": 2.0,
                            "provider_id": "blender_local",
                            "source_video": str(moving_src),
                            "prompt": "noqa run",
                        }
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-noqa",
                    output_dir=stale_qa_dir,
                    run_qa=False,
                ),
            )
            assert noqa_res["shots"][0]["qa_receipt"] is None

            # 6c. Terminal failure WITH positive reported cost marks UNKNOWN_OUTCOME (not RELEASED)
            c_billed_fail = httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda r: httpx.Response(
                        201,
                        json={
                            "request_id": "hf-bf-1",
                            "status_url": "https://api.higgsfield.ai/requests/hf-bf-1/status",
                        },
                    )
                    if r.method == "POST"
                    else httpx.Response(
                        200, json={"status": "failed", "actual_cost_usd": "0.15", "error": "oom"}
                    )
                )
            )
            hf.set_http_client(c_billed_fail, allow_in_test=True)  # type: ignore[attr-defined]
            with pytest.raises(RuntimeError, match="UNKNOWN_OUTCOME"):
                await materialize_shot_manifest_plates(
                    {
                        "subject_id": "bf_sub",
                        "fps": 30,
                        "resolution": [360, 640],
                        "shots": [
                            {
                                "id": "s_bf",
                                "duration_s": 2.0,
                                "provider_id": "higgsfield",
                                "prompt": "billed failure",
                            }
                        ],
                    },
                    container,
                    PlateBridgeOptions(
                        project_id="proj-bf",
                        output_dir=tmp_path / "out_bf",
                        run_qa=False,
                        poll_base_s=0.005,
                    ),
                )
            with container.db.read_connection() as conn:
                bf_st = conn.execute(
                    "SELECT status FROM credit_ledger WHERE project_id = ?",
                    ("proj-bf",),
                ).fetchone()["status"]
            assert bf_st == "UNKNOWN_OUTCOME"
            await c_billed_fail.aclose()
    finally:
        await container.aclose()

    # 7. Standalone stdlib-only Python (simulating Blender's bundled Python without httpx/argon2)
    # MUST be able to import scripts/blender_cutaway/render_cutaway_manifest.py cleanly.
    repo_root = REPO_ROOT
    probe_code = (
        "import sys; "
        f"sys.path.insert(0, {str(repo_root)!r}); "
        "import scripts.blender_cutaway.render_cutaway_manifest as m; "
        "assert callable(m.validate_shot_manifest) and callable(m.mux_frames_to_mp4); "
        "print('BLENDER_STDLIB_IMPORT_OK')"
    )
    proc = subprocess.run(  # noqa: S603 - fixed local python probe
        [sys.executable, "-S", "-c", probe_code],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    assert "BLENDER_STDLIB_IMPORT_OK" in proc.stdout

    # 8. Real probe_media() + run_silent_plate_qa() catch audio stream lacking codec_name
    from persiancraft.pipeline import media_qa as mqa

    ffprobe_json_unknown_audio = json.dumps(
        {
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "pix_fmt": "yuv420p",
                    "width": 360,
                    "height": 640,
                    "avg_frame_rate": "30/1",
                    "duration": "2.0",
                },
                {
                    "codec_type": "audio",
                    "sample_rate": "48000",
                    "channels": 2,
                },
            ],
            "format": {"duration": "2.0"},
        }
    )
    monkeypatch.setattr(
        mqa,
        "_run",
        lambda _cmd, **_kw: subprocess.CompletedProcess(
            args=[], returncode=0, stdout=ffprobe_json_unknown_audio, stderr=""
        ),
    )
    monkeypatch.setattr(
        mqa,
        "measure_video",
        lambda _p, _b, _d, **_kw: {
            "black_longest_s": 0.0,
            "black_ratio": 0.0,
            "freeze_longest_s": 0.0,
        },
    )
    fake_plate = tmp_path / "unknown_acodec.mp4"
    fake_plate.write_bytes(b"0" * 64)
    probed = mqa.probe_media(fake_plate, "/bin/true")
    assert probed["has_audio"] is True and probed["acodec"] is None
    qa_unknown_audio = run_silent_plate_qa(
        fake_plate,
        width=360,
        height=640,
        fps=30.0,
        duration_s=2.0,
        ffmpeg_bin="/bin/true",
        ffprobe_bin="/bin/true",
    )
    assert qa_unknown_audio["verdict"] == "FAIL"
    assert "audio_stream_forbidden" in qa_unknown_audio["failed_ids"]


@pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe required for B2 test")
@pytest.mark.asyncio
async def test_v7_wave4_b2_keyframe_url_ssrf_blocked_and_cas_metadata_sanitized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B2: Keyframe URLs must pass HTTPS:443 SSRF validation & strip secrets before CAS write."""
    from decimal import Decimal

    from persiancraft.core.security import SecurityViolationError
    from persiancraft.providers.video_gen import plate_bridge as pb

    # 1. Direct _parse_keyframe_output() rejects SSRF IP literals, HTTP, non-443 ports & userinfo
    for bad_url in (
        "https://169.254.169.254/latest/meta-data/iam/security-credentials/",
        "https://127.0.0.1/internal.png",
        "https://[::1]/internal.png",
        "https://cdn.fal.media:8443/frame.png",
        "http://cdn.fal.media/frame.png",
        "https://user:secretpass@cdn.fal.media/frame.png",
    ):
        with pytest.raises(SecurityViolationError):
            pb._parse_keyframe_output(
                {"image_url": bad_url, "cost_usd": "0.003"},
                default_cost_usd=Decimal("0.003"),
            )

    # 2. End-to-end keyframe->I2V flow: hostile metadata URL blocked BEFORE I2V submit_job!
    moving_src = gen_moving_mp4(tmp_path / "b2_moving.mp4", duration_s=5.0)
    moving_bytes = moving_src.read_bytes()
    monkeypatch.setenv("WAVESPEED_API_KEY", "ws-b2-ssrf-key-0000")
    monkeypatch.setenv("FAL_KEY", "fal-b2-ssrf-key-0000")
    cfg = isolated_settings(tmp_path / "b2_ws")
    container = build_container(cfg)
    try:
        i2v_submits: list[dict[str, Any]] = []
        kf_return_url = ["https://169.254.169.254/latest/meta-data"]

        def _fal_b2_handler(request: httpx.Request) -> httpx.Response:
            if "flux/schnell" in request.url.path and request.method == "POST":
                return httpx.Response(200, json={"images": [{"url": kf_return_url[0]}]})
            return httpx.Response(404)

        def _ws_b2_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and "/api/v3/" in request.url.path:
                i2v_submits.append(json.loads(request.content.decode("utf-8")))
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "id": "ws-b2-1",
                            "urls": {
                                "get": "https://api.wavespeed.ai/api/v3/predictions/ws-b2-1/result"
                            },
                        }
                    },
                )
            if request.method == "GET" and "/predictions/ws-b2-1/result" in request.url.path:
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "status": "completed",
                            "outputs": ["https://cdn.wavespeed.ai/b2.mp4"],
                            "cost_usd": "0.10",
                        }
                    },
                )
            return httpx.Response(404)

        c_fal = httpx.AsyncClient(transport=httpx.MockTransport(_fal_b2_handler))
        c_ws = httpx.AsyncClient(transport=httpx.MockTransport(_ws_b2_handler))
        fal = container.registry.get("fal")
        ws = container.registry.get("wavespeed")
        fal.set_http_client(c_fal, allow_in_test=True)  # type: ignore[attr-defined]
        ws.set_http_client(c_ws, allow_in_test=True)  # type: ignore[attr-defined]
        cdn_ok = httpx.MockTransport(lambda _r: httpx.Response(200, content=moving_bytes))

        with pytest.raises(SecurityViolationError):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "b2_ssrf",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s_ssrf",
                            "duration_s": 5.0,
                            "mode": "t2v",
                            "hero_consistency": True,
                            "prompt": "hostile keyframe ssrf test",
                        }
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-b2-ssrf",
                    output_dir=tmp_path / "out_b2_ssrf",
                    run_qa=False,
                    poll_base_s=0.005,
                ),
                resolver=lambda _h: ["93.184.216.34"],
                cdn_transport=cdn_ok,
            )
        assert len(i2v_submits) == 0

        # 3. Signed keyframe URL query token MUST NOT persist in staging OR CAS .meta.json!
        kf_return_url[0] = (
            "https://cdn.fal.media/out/kf_signed.png?token=LEAKED_KF_TOKEN_12345&sig=SECRET#frag"
        )
        out_b2_ok = tmp_path / "out_b2_ok"
        real_put = container.video_cas.put_file
        staged_meta_snapshots: list[str] = []

        def _spy_put(*args: Any, **kwargs: Any) -> Path:
            for meta_f in (out_b2_ok / ".videogen_staging").glob("*.meta.json"):
                staged_meta_snapshots.append(meta_f.read_text(encoding="utf-8"))
            return real_put(*args, **kwargs)

        monkeypatch.setattr(container.video_cas, "put_file", _spy_put)
        res_ok = await materialize_shot_manifest_plates(
            {
                "subject_id": "b2_signed",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [
                    {
                        "id": "s_signed",
                        "duration_s": 5.0,
                        "mode": "t2v",
                        "hero_consistency": True,
                        "prompt": "signed keyframe url scrub test",
                    }
                ],
            },
            container,
            PlateBridgeOptions(
                project_id="proj-b2-signed",
                output_dir=out_b2_ok,
                run_qa=False,
                poll_base_s=0.005,
            ),
            resolver=lambda _h: ["93.184.216.34"],
            cdn_transport=cdn_ok,
        )
        assert len(i2v_submits) == 1
        assert staged_meta_snapshots
        for snap in staged_meta_snapshots:
            assert "LEAKED_KF_TOKEN_12345" not in snap
            assert "SECRET" not in snap
            assert "#frag" not in snap
        cas_key = res_ok["shots"][0]["cas_key"]
        perm_meta_text = container.video_cas.meta_path(cas_key).read_text(encoding="utf-8")
        assert "LEAKED_KF_TOKEN_12345" not in perm_meta_text
        assert "SECRET" not in perm_meta_text
        assert "#frag" not in perm_meta_text
        perm_meta = json.loads(perm_meta_text)
        assert perm_meta["keyframe_url"] == "https://cdn.fal.media/out/kf_signed.png"

        await c_fal.aclose()
        await c_ws.aclose()
    finally:
        await container.aclose()


@pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe required for PR47-Fix-B tests")
@pytest.mark.asyncio
async def test_pr47_fix_b_norm_race_receipt_raw_digest_key_and_cancel_materialize(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR47-Fix-B: MAJOR #7 (CAS race receipt match), #10 (raw digest in norm key), Minor 1451."""
    import asyncio
    import threading

    from persiancraft.pipeline.media_qa import verify_receipt

    src_a = gen_moving_mp4(tmp_path / "raw_a.mp4", duration_s=2.0)
    src_b = gen_moving_mp4(tmp_path / "raw_b.mp4", duration_s=2.5)
    bytes_a = src_a.read_bytes()
    bytes_b = src_b.read_bytes()
    assert bytes_a != bytes_b

    monkeypatch.setenv("HIGGSFIELD_API_KEY", "test-hf-pr47b-h-" + "00000000")
    cfg = isolated_settings(tmp_path / "pr47b_hard_ws")
    container = build_container(cfg)
    try:
        # 1. MAJOR #7: Simulate concurrent writer winning put_normalized_plate with DIFFERENT bytes.
        # Published plate + QA receipt MUST still pass verify_receipt (exact matching SHA-256)!
        winner_plate = tmp_path / "winner_norm.mp4"
        normalize_video_plate(
            src_b,
            winner_plate,
            fps=30,
            width=360,
            height=640,
            n_frames=60,
            profile="4gb_safe",
        )
        winner_receipt = run_silent_plate_qa(
            winner_plate, width=360, height=640, fps=30.0, duration_s=2.0
        )
        assert winner_receipt["verdict"] == "PASS"

        real_put_norm = container.video_cas.put_normalized_plate

        def _racy_put_norm(norm_key: str, _src: Path, _qa: dict[str, Any], **kwargs: Any) -> Path:
            # First commit the OTHER process's (winner_plate, winner_receipt) into CAS!
            return real_put_norm(
                norm_key, winner_plate, winner_receipt, metadata=kwargs.get("metadata")
            )

        monkeypatch.setattr(container.video_cas, "put_normalized_plate", _racy_put_norm)
        out_m7 = tmp_path / "out_m7"
        res_m7 = await materialize_shot_manifest_plates(
            {
                "subject_id": "m7_race",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [
                    {
                        "id": "s_race",
                        "duration_s": 2.0,
                        "provider_id": "blender_local",
                        "source_video": str(src_a),
                        "prompt": "concurrent normalized cas race",
                    }
                ],
            },
            container,
            PlateBridgeOptions(
                project_id="proj-m7-race",
                output_dir=out_m7,
                profile="4gb_safe",
                run_qa=True,
            ),
        )
        ok_rec, problems = verify_receipt(
            Path(res_m7["shots"][0]["qa_receipt"]),
            expected_artifact=Path(res_m7["shots"][0]["plate_mp4"]),
        )
        assert ok_rec, problems
        monkeypatch.setattr(container.video_cas, "put_normalized_plate", real_put_norm)

        # 2. MAJOR #10: Truncated raw CAS blob regenerated with new bytes MUST NOT reuse
        # obsolete normalized plate from earlier raw blob!
        dl_payload = [bytes_a]
        submit_seq = [0]

        def _hf_m10_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                submit_seq[0] += 1
                return httpx.Response(
                    201,
                    json={
                        "request_id": f"hf-m10-{submit_seq[0]}",
                        "status_url": f"https://api.higgsfield.ai/requests/hf-m10-{submit_seq[0]}/status",
                    },
                )
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "video_url": f"https://cdn.higgsfield.ai/m10_{submit_seq[0]}.mp4",
                    "actual_cost_usd": "0.10",
                },
            )

        c_m10 = httpx.AsyncClient(transport=httpx.MockTransport(_hf_m10_handler))
        hf = container.registry.get("higgsfield")
        hf.set_http_client(c_m10, allow_in_test=True)  # type: ignore[attr-defined]
        cdn_m10 = httpx.MockTransport(lambda _r: httpx.Response(200, content=dl_payload[0]))
        m10_manifest = {
            "subject_id": "m10_trunc",
            "fps": 30,
            "resolution": [360, 640],
            "shots": [
                {
                    "id": "s_trunc",
                    "duration_s": 2.0,
                    "provider_id": "higgsfield",
                    "prompt": "raw digest normalized key test",
                }
            ],
        }
        res_m10_1 = await materialize_shot_manifest_plates(
            m10_manifest,
            container,
            PlateBridgeOptions(
                project_id="proj-m10-1",
                output_dir=tmp_path / "out_m10_1",
                profile="4gb_safe",
                run_qa=True,
                poll_base_s=0.005,
            ),
            resolver=lambda _h: ["93.184.216.34"],
            cdn_transport=cdn_m10,
        )
        raw_key = res_m10_1["shots"][0]["cas_key"]
        raw_blob = container.video_cas.lookup(raw_key)
        assert raw_blob is not None
        # Truncate the raw CAS blob on disk while leaving the normalized CAS entry intact!
        raw_blob.chmod(0o644)
        raw_blob.write_bytes(b"trunc")
        assert container.video_cas.lookup(raw_key) is None

        # Regenerate with DIFFERENT raw bytes (bytes_b) -> MUST re-normalize (NOT norm CAS hit)!
        dl_payload[0] = bytes_b
        res_m10_2 = await materialize_shot_manifest_plates(
            m10_manifest,
            container,
            PlateBridgeOptions(
                project_id="proj-m10-2",
                output_dir=tmp_path / "out_m10_2",
                profile="4gb_safe",
                run_qa=True,
                poll_base_s=0.005,
            ),
            resolver=lambda _h: ["93.184.216.34"],
            cdn_transport=cdn_m10,
        )
        assert res_m10_2["shots"][0]["normalized_cas_hit"] is False
        ok_m10, probs_m10 = verify_receipt(
            Path(res_m10_2["shots"][0]["qa_receipt"]),
            expected_artifact=Path(res_m10_2["shots"][0]["plate_mp4"]),
        )
        assert ok_m10, probs_m10

        # 3. Minor plate_bridge.py:1451: Sibling cancellation during materialize_plate waits
        # for worker thread before cleaning up staged files (no orphan staged file & no publish).
        entered_mat = threading.Event()
        release_mat = threading.Event()
        real_mat = container.video_cas.materialize_plate

        def _slow_materialize(src_plate: Path | str, dest_path: Path) -> Path:
            entered_mat.set()
            release_mat.wait(timeout=5.0)
            return real_mat(src_plate, dest_path)

        monkeypatch.setattr(container.video_cas, "materialize_plate", _slow_materialize)
        out_cancel = tmp_path / "out_cancel_mat"
        task_cancel = asyncio.create_task(
            materialize_shot_manifest_plates(
                m10_manifest,
                container,
                PlateBridgeOptions(
                    project_id="proj-m1451",
                    output_dir=out_cancel,
                    profile="4gb_safe",
                    run_qa=True,
                ),
            )
        )
        for _ in range(200):
            if entered_mat.is_set():
                break
            await asyncio.sleep(0.01)
        assert entered_mat.is_set()
        task_cancel.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task_cancel
        release_mat.set()
        # Drain retained cleanup task so deferred staged unlink completes
        from persiancraft.providers.video_gen import plate_bridge as pb_mod

        if pb_mod._RETAINED_CLEANUP_TASKS:
            await asyncio.gather(*list(pb_mod._RETAINED_CLEANUP_TASKS), return_exceptions=True)
        assert not (out_cancel / "s_trunc.mp4").exists()
        assert list(out_cancel.glob("*.qa_staged*")) == []

        await c_m10.aclose()
    finally:
        await container.aclose()


@pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe required for R3 QA test")
@pytest.mark.asyncio
async def test_pr47_r3_major9_tampered_normalized_blob_same_size_triggers_renormalization(
    tmp_path: Path,
) -> None:
    """R3 MAJOR #9: Same-size tampered normalized CAS blob MUST miss QA lookup & be replaced."""
    import hashlib

    from persiancraft.pipeline.media_qa import verify_receipt
    from persiancraft.providers.video_gen import plate_bridge as pb
    from persiancraft.providers.video_gen.cas import (
        compute_normalized_plate_key,
        compute_video_cas_key,
    )

    src_clip = gen_moving_mp4(tmp_path / "r3_m9_src.mp4", duration_s=2.0)
    cfg = isolated_settings(tmp_path / "r3_m9_ws")
    container = build_container(cfg)
    try:
        manifest = {
            "subject_id": "r3_m9_tamper",
            "fps": 30,
            "resolution": [360, 640],
            "shots": [
                {
                    "id": "s_tamper",
                    "duration_s": 2.0,
                    "provider_id": "blender_local",
                    "source_video": str(src_clip),
                    "prompt": "r3 major9 normalized blob digest verification",
                }
            ],
        }
        # 1. Cold run populates normalized Rec. 709 plate CAS + PASS QA receipt
        out_1 = tmp_path / "out_r3_m9_1"
        res_1 = await materialize_shot_manifest_plates(
            manifest,
            container,
            PlateBridgeOptions(
                project_id="proj-r3-m9-1",
                output_dir=out_1,
                profile="4gb_safe",
                run_qa=True,
            ),
        )
        assert res_1["shots"][0]["normalized_cas_hit"] is False
        ok_1, probs_1 = verify_receipt(
            Path(res_1["shots"][0]["qa_receipt"]),
            expected_artifact=Path(res_1["shots"][0]["plate_mp4"]),
        )
        assert ok_1, probs_1

        # Compute exact norm_key and flip bytes inside the cached normalized blob WITHOUT
        # changing its file size!
        req = pb._build_shot_request(manifest["shots"][0], width=360, height=640, fps=30)
        bl_adapter = container.registry.get("blender_local")
        bl_model = bl_adapter._resolve_model_id(req)  # type: ignore[attr-defined]
        raw_cas_key, _ = compute_video_cas_key(
            provider="blender_local", model_id=bl_model, req=req, billed_duration_sec=2.0
        )
        raw_sha = hashlib.sha256(src_clip.read_bytes()).hexdigest()
        norm_raw_key = hashlib.sha256(f"{raw_cas_key}:{raw_sha}".encode()).hexdigest()
        norm_key = compute_normalized_plate_key(
            norm_raw_key, width=360, height=640, fps=30, frame_count=60, profile="bt709_tv:4gb_safe"
        )
        norm_meta = container.video_cas.read_metadata(norm_key)
        assert norm_meta is not None
        norm_blob = container.video_cas._shard_dir(norm_key) / str(norm_meta["filename"])
        orig_bytes = norm_blob.read_bytes()
        tampered_bytes = bytes([orig_bytes[0] ^ 0xFF]) + orig_bytes[1:]
        assert len(tampered_bytes) == len(orig_bytes)
        norm_blob.chmod(0o644)
        norm_blob.write_bytes(tampered_bytes)
        norm_blob.chmod(0o444)

        # 2. Second QA-enabled run MUST treat tampered entry as miss, re-normalize & replace CAS!
        out_2 = tmp_path / "out_r3_m9_2"
        res_2 = await materialize_shot_manifest_plates(
            manifest,
            container,
            PlateBridgeOptions(
                project_id="proj-r3-m9-2",
                output_dir=out_2,
                profile="4gb_safe",
                run_qa=True,
            ),
        )
        assert res_2["shots"][0]["normalized_cas_hit"] is False
        ok_2, probs_2 = verify_receipt(
            Path(res_2["shots"][0]["qa_receipt"]),
            expected_artifact=Path(res_2["shots"][0]["plate_mp4"]),
        )
        assert ok_2, probs_2

        # 3. Third run hits the freshly repaired normalized CAS entry without FFmpeg!
        out_3 = tmp_path / "out_r3_m9_3"
        res_3 = await materialize_shot_manifest_plates(
            manifest,
            container,
            PlateBridgeOptions(
                project_id="proj-r3-m9-3",
                output_dir=out_3,
                profile="4gb_safe",
                run_qa=True,
            ),
        )
        assert res_3["shots"][0]["normalized_cas_hit"] is True
        ok_3, probs_3 = verify_receipt(
            Path(res_3["shots"][0]["qa_receipt"]),
            expected_artifact=Path(res_3["shots"][0]["plate_mp4"]),
        )
        assert ok_3, probs_3
    finally:
        await container.aclose()


@pytest.mark.asyncio
async def test_plate_bridge_strict_bool_audio_legacy_v1_guards_and_pre_prep_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Audio forwarding/bool validation, legacy v1 CAS/staging/RunPod guards & pre-prep claim."""
    # 1. _build_shot_request forwards generate_audio/audio_prompt & rejects non-bool generate_audio
    req_audio = _build_shot_request(
        {
            "id": "s_aud",
            "duration_s": 5.0,
            "prompt": "turbine spool",
            "generate_audio": True,
            "audio_prompt": "deep jet turbine hum",
        },
        width=1080,
        height=1920,
        fps=30,
    )
    assert req_audio.generate_audio is True
    assert req_audio.audio_prompt == "deep jet turbine hum"
    with pytest.raises(ValueError, match="generate_audio must be a boolean"):
        _build_shot_request(
            {"id": "s1", "duration_s": 5.0, "generate_audio": "false"},
            width=1080,
            height=1920,
            fps=30,
        )

    monkeypatch.setenv("FAL_KEY", "fal_id:fal_sec")
    cfg = isolated_settings(tmp_path / "v1_guards")
    cat = load_video_providers_catalog(cfg)
    src_mp4 = tmp_path / "src_v1.mp4"
    src_mp4.write_bytes(valid_mp4_bytes())
    container = build_container(cfg)
    try:
        fal_model = str(
            cat.providers["fal"].extra.get("t2v_default_model")
            or "fal-ai/kling-video/v2.6/pro/text-to-video"
        )

        # 2. Unverified pre-v2 CAS entry blocks silent regeneration (0 credits spent)
        req_unv = VideoGenRequest(
            prompt="unverified legacy", mode="t2v", duration_sec=5.0, seed=12
        )
        v1_unv, _ = compute_legacy_video_cas_key_v1(
            provider="fal", model_id=fal_model, req=req_unv
        )
        container.video_cas.put_file(v1_unv, src_mp4, metadata={"provider": "fal"})
        with pytest.raises(RuntimeError, match="allow_legacy_cas_regeneration"):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "v1_block",
                    "fps": 30,
                    "resolution": [1080, 1920],
                    "shots": [
                        {
                            "id": "s1",
                            "duration_s": 5.0,
                            "provider_id": "fal",
                            "prompt": "unverified legacy",
                            "seed": 12,
                        }
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-v1-block",
                    output_dir=tmp_path / "out_v1_block",
                    run_qa=False,
                ),
            )
        assert (
            container.ledger.project_spent_or_reserved("proj-v1-block", spend_category="video_gen")
            == 0
        )

        # 3. Sidecar-free committed v1 staged clip blocks regeneration
        out_staged = tmp_path / "out_v1_staged"
        staging_dir = out_staged / ".videogen_staging"
        staging_dir.mkdir(parents=True, exist_ok=True)
        shot_req = VideoGenRequest(
            prompt="pre-cutover staged",
            mode="t2v",
            duration_sec=5.0,
            aspect_ratio="9:16",
            width=1080,
            height=1920,
            fps=30,
        )
        v1_staged_key, _ = compute_legacy_video_cas_key_v1(
            provider="fal", model_id=fal_model, req=shot_req
        )
        res_old = container.ledger.reserve_with_intent(
            "proj-v1-staged", v1_staged_key, "fal", fal_model, 100
        )
        container.ledger.commit(res_old, 100)
        (staging_dir / f"{v1_staged_key}.{res_old}.mp4").write_bytes(valid_mp4_bytes())
        with pytest.raises(RuntimeError, match="Unverified pre-v2 staged clip"):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "v1_staged_guard",
                    "fps": 30,
                    "resolution": [1080, 1920],
                    "shots": [
                        {
                            "id": "s_v1",
                            "duration_s": 5.0,
                            "provider_id": "fal",
                            "model_id": fal_model,
                            "prompt": "pre-cutover staged",
                        }
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-v1-staged-run",
                    output_dir=out_staged,
                    run_qa=False,
                    allow_legacy_cas_regeneration=False,
                ),
            )

        # 4. Pre-v2 RunPod workflow hash (cfg: 7.0) finds pre-v2 CAS clip & blocks regeneration
        wf_float = {"1": {"class_type": "KSampler", "inputs": {"cfg": 7.0, "batch_size": 1}}}
        v2_wf_hash = validate_comfyui_workflow_single_batch(wf_float)
        v1_wf_hash = compute_legacy_comfyui_workflow_hash_v1(wf_float)
        assert v2_wf_hash != v1_wf_hash
        rp_model = cat.providers["runpod_comfy"].default_model or "comfyui-wan22-l40s"
        rp_req_float = VideoGenRequest(
            prompt="runpod pre-v2 float cfg",
            mode="t2v",
            model_id=rp_model,
            duration_sec=5.0,
            aspect_ratio="9:16",
            width=1080,
            height=1920,
            fps=30,
            provider_params={"workflow": wf_float},
        )
        v1_rp_key, _ = compute_legacy_video_cas_key_v1(
            provider="runpod_comfy",
            model_id=rp_model,
            req=rp_req_float,
            workflow_hash=v1_wf_hash,
        )
        container.video_cas.put_file(
            v1_rp_key, src_mp4, ext="mp4", metadata={"provider": "runpod_comfy"}
        )
        with pytest.raises(RuntimeError, match="Unverified pre-v2 Video CAS entry"):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "rp_pre_v2_float",
                    "fps": 30,
                    "resolution": [1080, 1920],
                    "shots": [
                        {
                            "id": "s_rp_float",
                            "duration_s": 5.0,
                            "provider_id": "runpod_comfy",
                            "model_id": rp_model,
                            "prompt": "runpod pre-v2 float cfg",
                            "provider_params": {"workflow": wf_float},
                        }
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-rp-pre-v2-float",
                    output_dir=tmp_path / "out_rp_float",
                    run_qa=False,
                    allow_legacy_cas_regeneration=False,
                ),
            )

        # 5. Failed pre-prep claim_reserved_dispatch aborts before prepare_submission (0 uploads)
        fal_inst = container.registry.get("fal")
        assert isinstance(fal_inst, FalVideoProvider)
        prep_called = [0]
        orig_claim = container.ledger.claim_reserved_dispatch

        async def _spy_prep(r: VideoGenRequest) -> VideoGenRequest:
            prep_called[0] += 1
            return r

        monkeypatch.setattr(container.ledger, "claim_reserved_dispatch", lambda _rid: False)
        monkeypatch.setattr(fal_inst, "prepare_submission", _spy_prep)
        try:
            with pytest.raises(RuntimeError, match="no longer RESERVED before preparation"):
                await materialize_shot_manifest_plates(
                    {
                        "subject_id": "pre_prep_claim",
                        "fps": 30,
                        "resolution": [1080, 1920],
                        "shots": [
                            {
                                "id": "s_pre",
                                "duration_s": 5.0,
                                "provider_id": "fal",
                                "prompt": "abort before upload",
                            }
                        ],
                    },
                    container,
                    PlateBridgeOptions(
                        project_id="proj-pre-prep-claim",
                        output_dir=tmp_path / "out_pre_prep",
                        run_qa=False,
                    ),
                )
            assert prep_called[0] == 0
        finally:
            monkeypatch.setattr(container.ledger, "claim_reserved_dispatch", orig_claim)
    finally:
        await container.aclose()
